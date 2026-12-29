#include "atomiverse/cpu/scf/internal/ts_rks_response.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/linear_solve.h"
#include "atomiverse/cpu/scf/internal/gradient.h"
#include "atomiverse/cpu/scf/internal/hamiltonian_builder.h"
#include "atomiverse/cpu/scf/internal/xc_response_kernel.h"
#include "atomiverse/cpu/scf/rks.h"

#include <cmath>
#include <numeric>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
using xt::linalg::dot;

TsRksResponse::TsRksResponse(const SlaterDeterminant& det, IntegralView ints) : det_(det), ints_(ints)
{
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& c = det.coefficients(spin);
    const auto& eps = det.orbital_energies(spin);
    const auto& f = det.occupations(spin);
    if (!det.restricted() || c.shape()[0] != ints.S.shape()[0] || det.n_electrons_total() != ints.n_electrons)
        throw std::invalid_argument("TS response requires a matching restricted determinant");
    std::vector<std::size_t> occ;
    std::vector<std::size_t> virt;
    for (std::size_t p = 0; p < f.size(); ++p)
    {
        if (f(p) != 0 && f(p) != 1)
            throw std::invalid_argument("TS response requires integer occupations");
        (f(p) == 1 ? occ : virt).push_back(p);
    }
    occupied_ = xt::view(c, xt::all(), xt::keep(occ));
    virtuals_ = xt::view(c, xt::all(), xt::keep(virt));
    gaps_.resize({occ.size() * virt.size()});
    for (std::size_t a = 0; a < virt.size(); ++a)
    {
        for (std::size_t i = 0; i < occ.size(); ++i)
            gaps_(a * occ.size() + i) = eps(virt[a]) - eps(occ[i]);
    }
}

RealVector TsRksResponse::apply_lhs(const RealVector& rotations, const ExactJK& jk,
                                    const XcResponseKernel& kernel) const
{
    if (rotations.size() != gaps_.size())
        throw std::invalid_argument("TS response requires one amplitude per occupied-virtual pair");
    const RealMatrix x = xt::reshape_view(rotations, {virtuals_.shape()[1], occupied_.shape()[1]});
    const RealMatrix d = dot(dot(virtuals_, x), xt::transpose(occupied_));
    const RealMatrix dp = 2.0 * (d + xt::transpose(d));
    RealMatrix j;
    const JKRequest request{&dp, &j};
    jk.compute({&request, 1});
    const RealMatrix vo = dot(xt::transpose(virtuals_), dot(j, occupied_));
    // The singlet kernel acts on half the per-spin density variation.
    return gaps_ * rotations + xt::reshape_view(vo, {gaps_.size()}) + 2.0 * kernel.apply(rotations);
}

RealMatrix TsRksResponse::contract_density_response(const Frame& frame, const RKS& rks,
                                                    const RealMatrix& potential) const
{
    if (potential.shape() != ints_.S.shape())
        throw std::invalid_argument("TS response potential must have AO dimensions");
    if (rks.xc() != xc::XCType::PBE || rks.exact_exchange() || rks.coulomb() != Coulomb::Direct ||
        rks.density_fitting() != RI::None)
        throw std::invalid_argument("TS response requires PBE with exact Coulomb integrals");

    HamiltonianBuilder builder;
    RealVector response;
    {
        const auto atoms = ints_.elemental_atoms();
        MolecularGrid grid(atoms.data(), static_cast<int>(atoms.size()), rks.grid_level(), rks.n_radial(),
                           rks.n_angular());
        builder.prepare(ints_, false, rks.xc(), -1.0, rks.grid_level(), rks.n_radial(), rks.n_angular(), &grid,
                        RI::None, rks.aux_basis(), rks.coulomb(), rks.cfmm_order(), rks.cfmm_threshold(),
                        rks.max_memory_mb());
        const XcResponseKernel kernel(det_, ints_, rks.xc(), std::move(grid), Channel::singlet);
        const RealMatrix vo = dot(xt::transpose(virtuals_), dot(potential, occupied_));
        const RealVector rhs = -xt::reshape_view(vo, {gaps_.size()});
        response =
            linalg::solve_pcg([&](const RealVector& x) { return apply_lhs(x, builder.coulomb_engine(), kernel); },
                              gaps_, rhs, 1e-12, 400);
    }

    // For E(t) = E_KS + t Tr(VP) with V fixed in the moving AO basis,
    // d/dt grad E(t) at stationarity is V : grad P. One solve gives the
    // first-order orbitals for all 3N coordinates. The same occupied-space
    // normalization applies at both signs. Bound the rotation to limit O(t²) error.
    const double norm = std::sqrt(std::inner_product(response.begin(), response.end(), response.begin(), 0.0));
    constexpr double max_step = 0.05;
    constexpr double max_rotation = 1e-4;
    const double step = norm * max_step > max_rotation ? max_rotation / norm : max_step;
    const auto no = occupied_.shape()[1];
    const RealMatrix u = step * xt::reshape_view(response, {virtuals_.shape()[1], no});
    const RealMatrix delta = dot(virtuals_, u);
    const RealMatrix normalize = linalg::sym_power(xt::eye<double>(no) + dot(xt::transpose(u), u), -0.5);
    const ScfGradient gradient(MeanFieldType::KS, SpinType::Restricted, rks.xc(), rks.grid_level(), rks.n_radial(),
                               rks.n_angular(), std::nullopt);
    const auto forces = [&](double sign) {
        const RealMatrix c = dot(RealMatrix(occupied_ + sign * delta), normalize);
        const auto p = linalg::build_density_matrix(c, static_cast<int>(no), ints_.n_basis, 2.0);
        auto f = builder.step(ints_, true, p, p).F_alpha;
        // The multiplier 2 C(C^T F C)C^T carries the overlap derivative even at U=0.
        f += sign * step * potential;
        return gradient.compute_at_density(frame, ints_, c, f, {}, {}, 0.0).forces;
    };
    const auto plus = forces(1.0);
    const auto minus = forces(-1.0);
    return (minus - plus) *
           (units::convert(1.0, units::Force::eVPerAngstrom, units::Force::HartreePerBohr) / (2.0 * step));
}
} // namespace ATV::cpu::scf::internal
