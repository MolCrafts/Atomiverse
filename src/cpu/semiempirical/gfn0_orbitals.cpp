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
    if (width_ha > 0.)
        method.scaled_.resize(9 * n * std::min<std::size_t>(9 * n, kDensityBlock));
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

    // H and S are dead after diagonalization. Reuse their storage for
    // C_occ diag(f eps in Hartree) and its product W with C_occ^T.
    auto& weighted = H;
    auto& W = S;
    for (int o = 0; o < n_occ; ++o)
    {
        const double weight = occ[o] * eps(o) * kXtbEvInHartree;
        for (int mu = 0; mu < nao; ++mu)
            weighted(mu, o) = weight * C(mu, o);
    }
    linalg::internal::gemm('N', 'T', nao, nao, n_occ, 1.0, weighted.data(), nao, C.data(), nao, 0.0, W.data(), nao);
    // The gradient reads only P(mu, nu) for nu <= mu. Once W is complete,
    // overwrite the weighted coefficients with that triangle of C diag(f) C^T.
    auto& P = H;
    // The occupation response cancels d(TS) at fixed spin counts. Both
    // densities therefore use the same f, including the virtual tails.
    if (width_ha > 0)
    {
        for (int first = 0; first < n_occ; first += kDensityBlock)
        {
            const int count = std::min(kDensityBlock, n_occ - first);
            for (int j = 0; j < count; ++j)
            {
                const double weight = std::sqrt(occ[first + j]);
                for (int mu = 0; mu < nao; ++mu)
                    method.scaled_[j * nao + mu] = weight * C(mu, first + j);
            }
            linalg::internal::syrk_lower('N', nao, count, 1., method.scaled_.data(), nao, first ? 1. : 0., P.data(),
                                         nao);
        }
    }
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
    return e_ha;
}

} // namespace ATV::cpu::semiempirical
