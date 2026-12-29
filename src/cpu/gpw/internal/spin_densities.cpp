/// @file src/cpu/gpw/internal/spin_densities.cpp
/// @brief Densities of a converged solution (see header).
#include "atomiverse/cpu/gpw/internal/spin_densities.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/gpw/internal/multigrid.h"

namespace ATV::cpu::gpw::internal
{
namespace
{

using Cplx = std::complex<double>;

/// Σ_o weights_o c_o c_o†, with the coefficient of function i in orbital o
/// from @p C(i, o).
template <class Coefficients>
CplxMatrix weighted_sum(int nb, const std::vector<double>& weights, const Coefficients& C)
{
    CplxMatrix sum = xt::zeros<Cplx>({nb, nb});
    for (std::size_t o = 0; o < weights.size(); ++o)
    {
        if (weights[o] == 0.0)
            continue;
        for (int i = 0; i < nb; ++i)
        {
            const Cplx ci = weights[o] * C(i, o);
            for (int j = 0; j < nb; ++j)
                sum(i, j) += ci * std::conj(C(j, o));
        }
    }
    return sum;
}

/// Orbitals of one spin channel in the result of the solver.
struct Channel
{
    const std::vector<std::vector<Cplx>>& C_occ; ///< Occupied orbitals per k point, by rows.
    const std::vector<CplxMatrix>& C;            ///< All orbitals per k point.
    const std::vector<std::vector<double>>& f;   ///< Fractional occupations, or empty.
    const std::vector<std::vector<double>>& eps;
    int n_occ;
    double degeneracy;

    [[nodiscard]] bool fractional() const { return !f.empty(); }

    [[nodiscard]] bool covers(std::size_t nk) const
    {
        return eps.size() == nk && (fractional() ? C.size() == nk && f.size() == nk : C_occ.size() == nk);
    }

    /// Σ_o f_o c_o c_o†, with the factor ε_o when @p with_energy.
    [[nodiscard]] CplxMatrix density(std::size_t k, int nb, bool with_energy) const
    {
        std::vector<double> weights(n_occ, degeneracy);
        if (fractional())
        {
            weights = f[k];
            weights.resize(std::min({weights.size(), C[k].shape(1), eps[k].size()}));
            for (double& w : weights)
                w = std::abs(w) > 1e-14 ? w : 0.0;
        }
        else if (C_occ[k].size() != static_cast<std::size_t>(nb) * n_occ || std::cmp_less(eps[k].size(), n_occ))
        {
            throw std::invalid_argument("GPW k points: the occupied orbitals do not match the basis");
        }
        if (with_energy)
        {
            for (std::size_t o = 0; o < weights.size(); ++o)
                weights[o] *= eps[k][o];
        }
        if (fractional())
            return weighted_sum(nb, weights, C[k]);
        return weighted_sum(nb, weights, [&](std::size_t i, std::size_t o) { return C_occ[k][i * n_occ + o]; });
    }
};

} // namespace

template <class Matrix>
double spin_squared(std::span<const Matrix> P_alpha, std::span<const Matrix> P_beta, std::span<const Matrix> S,
                    std::span<const double> weights)
{
    double n_alpha = 0.0;
    double n_beta = 0.0;
    double overlap = 0.0;
    for (std::size_t k = 0; k < P_alpha.size(); ++k)
    {
        const Matrix a = xt::linalg::dot(P_alpha[k], S[k]);
        const Matrix b = xt::linalg::dot(P_beta[k], S[k]);
        for (std::size_t i = 0; i < a.shape(0); ++i)
        {
            n_alpha += weights[k] * std::real(a(i, i));
            n_beta += weights[k] * std::real(b(i, i));
            for (std::size_t j = 0; j < a.shape(1); ++j)
                overlap += weights[k] * std::real(a(i, j) * b(j, i));
        }
    }
    const double sz = 0.5 * (n_alpha - n_beta);
    return sz * (sz + 1.0) + n_beta - overlap;
}

template double spin_squared(std::span<const linalg::RealMatrix>, std::span<const linalg::RealMatrix>,
                             std::span<const linalg::RealMatrix>, std::span<const double>);
template double spin_squared(std::span<const CplxMatrix>, std::span<const CplxMatrix>, std::span<const CplxMatrix>,
                             std::span<const double>);

BlochDensities::BlochDensities(const GpwGeometry& geometry, const GpwDft& cfg, const GpwResult& scf,
                               const GpwWorkspace& workspace)
    : spins_(cfg.is_uks() ? 2 : 1)
{
    const std::size_t nk = geometry.kpoints.size();
    const int nb = geometry.ao.nb();
    const Channel channels[2] = {
        {scf.C_occ_k, scf.C_k, scf.f_k, scf.eps_k, spins_ == 2 ? cfg.n_alpha() : cfg.n_occ(), spins_ == 2 ? 1.0 : 2.0},
        {scf.C_occ_k_beta, scf.C_k_beta, scf.f_k_beta, scf.eps_k_beta, cfg.n_beta(), 1.0}};
    const bool smeared = cfg.smearing() != ATV::electronic::Smearing::none;
    for (int s = 0; s < spins_; ++s)
    {
        if (nk == 0 || !channels[s].covers(nk) || (smeared && !channels[s].fractional()))
            throw std::logic_error("GPW k points: the result does not hold the orbitals of every k point");
    }
    if (spins_ == 2 && scf.iterations > 0)
    {
        accepted_[0] = &workspace.accepted_P_k;
        accepted_[1] = &workspace.accepted_P_k_beta;
    }
    else if (spins_ == 1 && (!channels[0].fractional() || !geometry.product_grid.levels.empty()))
    {
        accepted_[0] = scf.iterations > 0 ? &workspace.accepted_P_k : &scf.P_k;
    }
    for (int s = 0; s < spins_; ++s)
    {
        for (std::size_t k = 0; k < nk && !accepted(); ++k)
            rebuilt_[s].push_back(channels[s].density(k, nb, /*with_energy=*/false));
        if (channel(s).size() != nk)
            throw std::logic_error("GPW k points: the density of the last potential is missing");
    }
    for (std::size_t k = 0; k < nk; ++k)
    {
        energy_weighted_.push_back(channels[0].density(k, nb, /*with_energy=*/true));
        if (spins_ == 2)
        {
            energy_weighted_[k] += channels[1].density(k, nb, /*with_energy=*/true);
            sum_.emplace_back(channel(0)[k] + channel(1)[k]);
        }
    }
}

std::vector<double> bloch_density_on_grid(const GpwGeometry& geometry, const std::vector<CplxMatrix>& density,
                                          double eps, std::vector<std::vector<double>>& cells)
{
    if (!geometry.product_grid.levels.empty())
    {
        cells = build_bloch_density_stack(geometry, density);
        return multigrid_collocate_rho_cells(geometry.product_grid, geometry.products, geometry.ao.nb(), cells, eps);
    }
    std::vector<double> rho(static_cast<std::size_t>(geometry.grid.npts()), 0.0);
    for (std::size_t k = 0; k < density.size(); ++k)
        collocate_density_k(geometry.kbg, static_cast<int>(k), density[k], geometry.kpoints[k].weight, rho);
    return rho;
}

} // namespace ATV::cpu::gpw::internal
