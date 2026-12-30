#include "atomiverse/cpu/scf/internal/casci_gradient.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/linear_solve.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"

namespace ATV::cpu::scf::internal
{
using Matrix = xt::xtensor<double, 2>;
using xt::linalg::dot;

Matrix casci_rotations(Matrix& I, const RealVector& eps, int core, int occ, int end)
{
    const int m = static_cast<int>(eps.size());
    if (core < 0 || core > occ || occ > end || end > m || I.shape(0) != eps.size() || I.shape(1) != eps.size() ||
        !std::ranges::all_of(eps, [](double x) { return std::isfinite(x); }) ||
        !std::ranges::all_of(I, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("CASCI response requires finite canonical orbital data and a valid partition");
    Matrix z = xt::zeros<double>({m, m});
    // Both orientations contribute to the overlap multiplier. Within a
    // single CAS subspace the energy is invariant to orthogonal rotations.
    auto eliminate = [&](int first, int split, int last) {
        for (int p = first; p < split; ++p)
        {
            for (int q = split; q < last; ++q)
            {
                const double gap = eps(q) - eps(p);
                if (!(gap > 1e-12))
                    throw std::invalid_argument("CASCI forces require separated canonical orbital spaces");
                z(p, q) = I(p, q) / gap;
                z(q, p) = -I(q, p) / gap;
                I(p, q) = I(q, p) = 0;
            }
        }
    };
    eliminate(0, core, occ);
    eliminate(occ, end, m);
    return z;
}

GradientResult casci_gradient(CasscfCycle& c, const SlaterDeterminant& det, const ExactJK& jk)
{
    const auto spin = SlaterDeterminant::Spin::alpha;
    const int occ = det.n_electrons(spin);
    const int m = c.n_mo;
    const int virt = m - occ;
    for (int i = 0; i < m; ++i)
    {
        if (det.occupations(spin)(i) != (i < occ ? 1.0 : 0.0))
            throw std::invalid_argument("CASCI forces require integer Aufbau occupations");
    }
    const Matrix density = c.ao_density();
    complete_cas_fock(c);
    auto& I = c.fock;
    const auto& eps = det.orbital_energies(spin);
    const auto& C = det.coefficients(spin);
    Matrix z = casci_rotations(I, eps, c.ncore, occ, c.ncore + c.ncas);
    const RealMatrix co = xt::view(C, xt::all(), xt::range(0, occ));
    const RealMatrix cv = xt::view(C, xt::all(), xt::range(occ, m));
    // One matrix-free singlet adjoint, independent of the number of nuclei.
    // Each application needs just one AO J/K contraction and two projections.
    auto twice_g = [&](const RealMatrix& d) {
        RealMatrix j;
        RealMatrix k;
        jk.compute(d, j, k);
        j *= 2;
        j -= k;
        return j;
    };
    const RealMatrix bare = dot(C, dot(z + xt::transpose(z), xt::transpose(C)));
    if (occ && virt)
    {
        const RealMatrix source = dot(xt::transpose(cv), dot(twice_g(bare), co));
        RealVector rhs = RealVector::from_shape({source.size()});
        RealVector gaps = RealVector::from_shape({source.size()});
        for (int a = 0; a < virt; ++a)
        {
            for (int i = 0; i < occ; ++i)
            {
                const int ai = a * occ + i;
                gaps(ai) = eps(occ + a) - eps(i);
                if (!(gaps(ai) > 1e-12))
                    throw std::invalid_argument("CASCI forces require a positive RHF gap");
                rhs(ai) = I(i, occ + a) - I(occ + a, i) - source(a, i);
                I(occ + a, i) = I(i, occ + a);
            }
        }
        auto apply = [&](const RealVector& y) -> RealVector {
            const Matrix amplitudes = xt::reshape_view(y, {virt, occ});
            const RealMatrix t = dot(cv, dot(amplitudes, xt::transpose(co)));
            const Matrix induced = dot(xt::transpose(cv), dot(twice_g(t + xt::transpose(t)), co));
            return gaps * y + xt::reshape_view(induced, {y.size()});
        };
        const double norm = xt::linalg::norm(rhs);
        if (norm > 1e-12)
        {
            const auto solution = linalg::solve_pcg(apply, gaps, rhs, 1e-12 / norm, 200);
            const RealVector residual = apply(solution) - rhs;
            if (!(xt::linalg::norm(residual) <= 1e-10))
                throw std::runtime_error("CASCI orbital response did not converge");
            xt::view(z, xt::range(occ, m), xt::range(0, occ)) = xt::reshape_view(solution, {virt, occ});
        }
        else if (!std::isfinite(norm))
        {
            throw std::runtime_error("Nonfinite CASCI response source");
        }
    }
    // W = sym[C (Ibar + 2 Z eps) C^T + 2 P G(R) P], P = H/2.
    const CasResponse response{det.density_total(), dot(C, dot(z + xt::transpose(z), xt::transpose(C)))};
    const auto& h = response.reference;
    I += 2.0 * z * eps;
    const Matrix w = dot(C, dot(I, xt::transpose(C))) + 0.25 * dot(h, dot(twice_g(response.relaxed_change), h));
    return contract_cas_gradient(c, density, 0.5 * (w + xt::transpose(w)), &response);
}
} // namespace ATV::cpu::scf::internal
