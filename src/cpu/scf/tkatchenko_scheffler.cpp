#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/core/dispersion/internal/ts.h"
#include "atomiverse/core/dispersion/internal/ts_tables.h"
#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/internal/ts_host.h"
#include "atomiverse/cpu/scf/nuclear_hessian.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu::scf
{
namespace
{
using ATV::dispersion::internal::TsAtom;
using ATV::dispersion::internal::TsPair;
constexpr std::array species{1, 6, 8};
constexpr auto free_atoms = [] {
    std::array<TsAtom, species.size()> result{};
    for (size_t i = 0; i < species.size(); ++i)
    {
        const auto& row = ATV::dispersion::internal::kTsFreeAtom[species[i] - 1];
        result[i] = {row[0], row[1], row[2]};
    }
    return result;
}();
constexpr auto free_pairs = [] {
    std::array<std::array<double, species.size()>, species.size()> result{};
    for (size_t i = 0; i < species.size(); ++i)
    {
        for (size_t j = 0; j < species.size(); ++j)
            result[i][j] = free_atoms[i].combine(free_atoms[j]);
    }
    return result;
}();
} // namespace
TkatchenkoScheffler::TkatchenkoScheffler(RHF& hf, double sr, double damping) : hf_(hf), sr_(sr), damping_(damping)
{
    internal::validate_ts_damping(sr, damping);
}

void TkatchenkoScheffler::validate_reference(const Frame& frame, std::span<std::size_t> index) const
{
    if (hf_.periodic() || frame.box.volume() != 0 || hf_.basis() != BasisSet::STO3G ||
        hf_.density_fitting() != RI::None || hf_.x2c() || hf_.dispersion() || !hf_.ghost_atoms().empty() ||
        !hf_.point_charges().empty() || hf_.external_field() != std::array<double, 3>{})
        throw std::invalid_argument("TS requires isolated vacuum STO-3G RHF without other corrections");
    const int n = frame.nlocal();
    const auto z = frame.span(kAtom_atomic_number);
    for (int a = 0; a < n; ++a)
    {
        const auto* it = std::ranges::find(species, z[a]);
        if (it == species.end())
            throw std::invalid_argument("Molecular TS requires H, C or O");
        if (!index.empty())
            index[a] = it - species.begin();
    }
}

std::vector<double> TkatchenkoScheffler::calc_volumes(Frame& frame)
{
    validate_reference(frame);
    hf_.calc_energy(frame);
    if (!hf_.converged())
        throw std::runtime_error("Hirshfeld volumes require a converged RHF density");
    const auto density = hf_.determinant().density_total();
    return internal::TsGrid(hf_.integral_view_(), density).volumes();
}

GradientResult TkatchenkoScheffler::calc_forces(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& f) { return calc_forces(f); });
    const int n = frame.nlocal();
    std::vector<std::size_t> index(n);
    validate_reference(frame, index);
    auto result = hf_.calc_forces(frame);
    const auto pack = hf_.integral_view_();
    check_hessian_preconditions("TkatchenkoScheffler::calc_forces", hf_.converged(), hf_.stop_reason(), pack);
    const auto& det = hf_.determinant();
    const auto density = det.density_total();
    const internal::TsGrid grid(pack, density);
    const auto v = grid.volumes();
    Correction ts;
    ts.grid_points = grid.size();
    auto& atoms = ts.atoms;
    atoms.reserve(n);
    for (int a = 0; a < n; ++a)
    {
        const auto scaled = free_atoms[index[a]].scaled(v[a]);
        atoms.push_back({v[a], scaled.alpha, scaled.c6, scaled.radius, 0});
    }
    double energy = 0;
    RealMatrix grad = xt::zeros<double>({n, 3});
    std::vector<double> lambda(n);
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b < a; ++b)
        {
            double delta[3];
            for (int k = 0; k < 3; ++k)
                delta[k] = pack.atoms[a].pos[k] - pack.atoms[b].pos[k];
            const double r = std::hypot(delta[0], delta[1], delta[2]);
            const TsPair pair{free_pairs[index[a]][index[b]], sr_, damping_};
            const auto term = pair.evaluate(r, v[a], v[b], atoms[a].radius, atoms[b].radius);
            energy += term.energy;
            lambda[a] += term.dva;
            lambda[b] += term.dvb;
            for (int k = 0; k < 3; ++k)
            {
                grad(a, k) += term.dr * delta[k] / r;
                grad(b, k) -= term.dr * delta[k] / r;
            }
        }
    }
    ts.fixed_forces = -grad;
    for (int a = 0; a < n; ++a)
        atoms[a].adjoint = lambda[a];
    const auto potential = grid.reverse(lambda, grad);
    // RHF nuclear skeleton and overlap response as in Hessian<RHF>::run.
    xt::xtensor<double, 4> rebuilt;
    if (!pack.ERI.size())
        rebuilt = pack.eri_working();
    const auto& eri = pack.ERI.size() ? pack.ERI : rebuilt;
    const internal::OrbitalHessian oh{det, eri};
    const IntegralDerivPack derivatives{pack};
    xt::xtensor<double, 4> df = derivatives.dT + derivatives.dV;
    accumulate_two_electron_fock_derivative(df, pack, density);
    internal::CphfPack cphf{det, oh, pack, eri, derivatives.dS, df};
    grad += cphf.contract_density_response(potential);
    ts.total = GradientResult{FromHartreeBohr{}, grad, energy};
    correction_ = std::move(ts);
    internal::apply_ts_correction(frame, result, correction_.total);
    return result;
}
} // namespace ATV::cpu::scf
