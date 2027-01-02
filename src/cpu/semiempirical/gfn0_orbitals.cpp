/// @file src/cpu/semiempirical/gfn0_orbitals.cpp
/// @brief GFN0 orbital filling, electronic entropy and density matrices.
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "gfn0_workspace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace ATV::cpu::semiempirical
{
namespace
{
constexpr int kDensityBlock = 128;

// Form the lower triangle of C diag(weight) C^T. Group columns by sign
// since occupied levels can have either sign. Leave the original upper
// triangle intact for the weak-coupling calculation.
void density_lower(const linalg::RealMatrix& C, int n_occ, auto weight, double* scaled, linalg::RealMatrix& result)
{
    const int n = static_cast<int>(C.shape(0));
    for (int first = 0; first < n_occ;)
    {
        const bool negative = weight(first) < 0;
        int count = 0;
        while (count < kDensityBlock && first + count < n_occ && (weight(first + count) < 0) == negative)
        {
            const double scale = std::sqrt(std::abs(weight(first + count)));
            for (int i = 0; i < n; ++i)
                scaled[count * n + i] = scale * C(i, first + count);
            ++count;
        }
        linalg::internal::syrk_lower('N', n, count, negative ? -1. : 1., scaled, n, first ? 1. : 0., result.data(), n);
        first += count;
    }
}

// An almost isolated AO (e.g. a p orbital normal to a molecular plane)
// has tiny off-diagonal densities, yet their overlap derivatives can be
// large. Reconstruct those entries from the small couplings themselves
// so that absolute errors in individual eigenvectors do not set the force.
void weak_densities(const linalg::GeneralizedEigenSolver& solver, int n_occ, const double* level, double* work,
                    linalg::RealMatrix& P, linalg::RealMatrix& W)
{
    using basis_data::kXtbEvInHartree;
    const auto& eps = solver.eigenvalues();
    const auto& C = solver.eigenvectors();
    const int n = static_cast<int>(eps.size());
    double* p = work;
    double* w = work + n;
    for (int i = 0; i < n; ++i)
    {
        const double h = level[i];
        const double below = h - eps(n_occ - 1);
        const double above = eps(n_occ) - h;
        const double f = below < above ? 2. : 0.;
        // Bound the row norm of (H - eps S)/(eps - h) across the gap.
        // Use this form only if it reduces sensitivity to eigenvector
        // errors by at least one order of magnitude. Keep all couplings.
        const double distance = std::max(below, above);
        const double limit = 0.1 * distance;
        double bound = 0.;
        for (int j = 0; j < n && bound < limit; ++j)
        {
            if (i == j)
                continue;
            const auto [a, b] = std::minmax(i, j);
            bound += std::abs(P(a, b) - h * W(a, b)) + distance * std::abs(W(a, b));
        }
        if (bound >= limit)
            continue;
        std::fill_n(work, 2 * n, 0.);
        for (int m = 0; m < n && bound > 0.; ++m)
        {
            double offset = 0.;
            double residual = 0.;
            for (int j = 0; j < n; ++j)
            {
                if (i == j)
                    continue;
                const auto [a, b] = std::minmax(i, j);
                const double sij = W(a, b);
                offset += sij * C(j, m);
                residual += (P(a, b) - eps(m) * sij) * C(j, m);
            }
            // HC = SC eps gives residual = (eps_m - h) C_im.
            // Subtract f times row i of S C C^T = I from P. The
            // divided difference vanishes on the same side of the gap.
            const double occ = m < n_occ ? 2. : 0.;
            const double pm = (occ == f ? 0. : (occ - f) * residual / (eps(m) - h)) - f * offset;
            const double wm = (h * pm + occ * residual) * kXtbEvInHartree;
            for (int j = 0; j < n; ++j)
            {
                p[j] += pm * C(j, m);
                w[j] += wm * C(j, m);
            }
        }
        for (int j = 0; j < n; ++j)
        {
            if (i == j)
                continue;
            const auto [a, b] = std::minmax(i, j);
            P(b, a) = p[j];
            W(b, a) = w[j];
        }
    }
}
} // namespace

double GFN0::last_homo_lumo_gap() const
{
    if (n_alpha_ == 0 || n_alpha_ >= orbital_energies_.size())
        return std::numeric_limits<double>::quiet_NaN();
    return orbital_energies_[n_alpha_] - orbital_energies_[n_alpha_ - 1];
}

double GFN0::last_electron_count() const { return std::accumulate(occupations_.begin(), occupations_.end(), 0.); }

void GFN0::clear_results_()
{
    Semiempirical::clear_results_();
    orbital_energies_.clear();
    n_alpha_ = 0;
    occupations_.clear();
    entropy_ = 0;
}

void GFN0::Basis::prepare_orbitals(GFN0& method, std::size_t n)
{
    const double temperature = method.electronic_temperature();
    width_ha = temperature > 0.1 ? temperature * internal::Gfn1Filling::reference_kb_eh : 0.;
    // Up to nine orbitals (s, p and d) per atom, even after a change of species.
    method.orbital_energies_.reserve(9 * n);
    method.occupations_.reserve(9 * n);
    method.scaled_.resize(9 * n * (1 + std::min<std::size_t>(9 * n, kDensityBlock)));
}

// Sum occupied levels [Eh]. For forces, replace H and S by the density
// and energy-weighted density. The entropy correction enters the total once.
double GFN0::Basis::band_energy(GFN0& method, internal::Gfn0Filling filling, bool want_grad, linalg::RealMatrix& H,
                                linalg::RealMatrix& S) const
{
    using basis_data::kXtbEvInHartree;
    linalg::GeneralizedEigenSolver solver(nao);
    solver.solve(H, S);
    const auto& eps = solver.eigenvalues();
    const auto& C = solver.eigenvectors();
    method.orbital_energies_.assign(eps.data(), eps.data() + eps.size());
    auto& occ = method.occupations_;
    occ.resize(nao);
    int n_occ = filling.occupied();
    method.n_alpha_ = n_occ;
    if (width_ha > 0)
    {
        // The eigensolver retains C. Borrow the first column of H for alpha.
        method.entropy_ = internal::Gfn1Filling::thermal_occupations(
            {eps.data(), eps.size()}, width_ha / kXtbEvInHartree, filling.pairs(), n_occ, occ, {H.data(), eps.size()});
        n_occ = nao;
        while (n_occ && occ[n_occ - 1] == 0)
            --n_occ;
    }
    else
    {
        for (int o = 0; o < nao; ++o)
            occ[o] = filling.occupation(o);
    }
    double e_ev = 0;
    for (int o = 0; o < n_occ; ++o)
        e_ev += occ[o] * eps(o);
    const double e_ha = e_ev * kXtbEvInHartree;
    if (!want_grad)
        return e_ha;

    // Keep the on-site energies and the strict upper triangles of H
    // and S. The gradient uses only the lower triangles of P and W.
    auto* level = method.scaled_.data();
    auto* scaled = level + nao;
    const bool gapped =
        width_ha == 0 && filling.pairs() == n_occ && n_occ > 0 && n_occ < nao && eps(n_occ - 1) < eps(n_occ);
    if (gapped)
    {
        for (int i = 0; i < nao; ++i)
            level[i] = H(i, i);
    }
    auto& P = H;
    auto& W = S;
    density_lower(C, n_occ, [&](int o) { return occ[o] * eps(o) * kXtbEvInHartree; }, scaled, W);
    // The occupation response cancels d(TS) at fixed spin counts. Both
    // densities therefore use the same f, including the virtual tails.
    if (width_ha > 0)
        density_lower(C, n_occ, [&](int o) { return occ[o]; }, scaled, P);
    else
    {
        const int pairs = filling.pairs();
        if (pairs > 0)
            linalg::internal::syrk_lower('N', nao, pairs, 2.0, C.data(), nao, 0.0, P.data(), nao);
        if (pairs < n_occ)
        {
            linalg::internal::syrk_lower('N', nao, n_occ - pairs, 1.0, &C(0, pairs), nao, pairs > 0 ? 1.0 : 0.0,
                                         P.data(), nao);
        }
    }
    if (gapped)
        weak_densities(solver, n_occ, level, scaled, P, W);
    return e_ha;
}

} // namespace ATV::cpu::semiempirical
