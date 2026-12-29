/// @file src/cpu/semiempirical/td_dftb2_kmesh.cpp
/// @brief Weighted q=0 extension of Niehaus et al., Phys. Rev. B 63, 085108 (2001).
#include "td_dftb2_kmesh.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
namespace
{

// An integer occupation at each k describes the ground state only if even
// the highest occupied band lies below the lowest unoccupied band globally.
void require_insulator(const BlochOrbitals& orbitals, int occupied)
{
    double top = -std::numeric_limits<double>::infinity();
    double bottom = std::numeric_limits<double>::infinity();
    for (const auto& eps : orbitals.energies_ev)
    {
        if (!std::ranges::all_of(eps, [](double e) { return std::isfinite(e); }))
            throw std::runtime_error("DFTB2::td_casida: non-finite band energy");
        top = std::max(top, eps[occupied - 1]);
        bottom = std::min(bottom, eps[occupied]);
    }
    if (!(bottom > top))
        throw std::runtime_error("DFTB2::td_casida: a positive indirect gap is required");
}

void solve_roots(TdDftbResult& out, const CplxMatrix& omega, int n_states)
{
    const int n = out.n_pair;
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q <= p; ++q)
        {
            const double error = std::abs(omega(p, q) - std::conj(omega(q, p)));
            if (!(error <= 1e-11 * std::max(1., std::abs(omega(p, q)))) || !std::isfinite(error))
                throw std::runtime_error("DFTB2::td_casida: non-Hermitian or non-finite response");
        }
    }
    out.bloch_casida_ev2.assign(omega.begin(), omega.end());
    std::vector<double> values;
    CplxMatrix vectors;
    linalg::eigh_hermitian(omega, values, vectors);
    out.energy_ev.resize(n_states);
    for (int s = 0; s < n_states; ++s)
    {
        if (!(values[s] > 0) || !std::isfinite(values[s]))
            throw std::runtime_error("DFTB2::td_casida: non-positive or non-finite Casida root");
        const double w = std::sqrt(values[s]);
        // LAPACK gives unit vectors. Divide the squared-energy residual by
        // 2ω to measure the first-order error in the excitation energy.
        double residual2 = 0;
        for (int p = 0; p < n; ++p)
        {
            Cplx r = -values[s] * vectors(p, s);
            for (int q = 0; q < n; ++q)
                r += omega(p, q) * vectors(q, s);
            residual2 += std::norm(r);
        }
        if (!(std::sqrt(residual2) * units::kEvInHartree / (2 * w) <= 1e-9))
            throw std::runtime_error("DFTB2::td_casida: root residual exceeds 1e-9 Ha");
        out.energy_ev[s] = w;
    }
}
} // namespace

void solve_bloch_casida(TdDftbResult& out, int n_states, int pairs_per_k, const SccResult& gs,
                        const BlochOrbitals& orbitals, const std::vector<int>& ao0, const GammaLattice& gamma,
                        const std::vector<double>& spin_w_ev)
{
    require_insulator(orbitals, gs.n_occ);
    const int n = out.n_pair;
    const int atoms = out.n_atoms;
    const int nk = n / pairs_per_k;
    CplxMatrix X = xt::zeros<Cplx>({atoms, n});
    std::vector<double> gaps(n);
    out.bloch_transition_charge.resize(static_cast<std::size_t>(n) * atoms);
    out.pair_k_frac.reserve(3 * static_cast<std::size_t>(n));
    out.pair_k_weight.reserve(n);
    int first = 0;
    for (std::size_t k = 0; k < gs.kpts.size(); ++k)
    {
        const auto& point = gs.kpts[k];
        const auto& C = orbitals.coefficients[k];
        const auto SC = linalg::c_mul(orbitals.overlap[k], C);
        const auto& eps = orbitals.energies_ev[k];
        // A regular mesh assigns 1/N to a single point and 2/N only to a
        // folded pair. Restore both columns, including the dark combination.
        const int copies = static_cast<int>(std::lround(point.weight * nk));
        if ((copies != 1 && copies != 2) || first + copies * pairs_per_k > n)
            throw std::runtime_error("DFTB2::td_casida: inconsistent folded mesh weight");
        const double weight = point.weight / copies;
        for (int copy = 0; copy < copies; ++copy)
        {
            for (int p = first; p < first + pairs_per_k; ++p)
            {
                for (double f : point.frac)
                    out.pair_k_frac.push_back(copy && f != 0.5 ? -f : f);
                out.pair_k_weight.push_back(weight);
                const int i = out.pair_occ[p];
                const int a = out.pair_virt[p];
                gaps[p] = eps[a] - eps[i];
                if (!(gaps[p] > 0) || !std::isfinite(gaps[p]))
                    throw std::runtime_error("DFTB2::td_casida: invalid vertical gap");
                const double scale = std::sqrt(weight * gaps[p]);
                Cplx sum = 0;
                for (int atom = 0; atom < atoms; ++atom)
                {
                    const auto index = static_cast<std::size_t>(p) * atoms + atom;
                    Cplx q = 0;
                    if (copy)
                    {
                        q = std::conj(
                            out.bloch_transition_charge[index - static_cast<std::size_t>(pairs_per_k) * atoms]);
                    }
                    else
                    {
                        for (int mu = ao0[atom]; mu < ao0[atom + 1]; ++mu)
                            q += 0.5 * (std::conj(C(mu, i)) * SC(mu, a) + std::conj(SC(mu, i)) * C(mu, a));
                    }
                    sum += q;
                    out.bloch_transition_charge[index] = q;
                    X(atom, p) = scale * q;
                }
                if (!(std::abs(sum) <= 1e-9))
                    throw std::runtime_error("DFTB2::td_casida: non-neutral transition charge");
            }
            first += pairs_per_k;
        }
    }

    if (first != n)
        throw std::runtime_error("DFTB2::td_casida: incomplete transition space");

    // Every vertical transition has zero momentum transfer. The same
    // periodic γ couples all k, so atom-space contraction costs O(A²N+AN²)
    // for A atoms and N transitions, before the dense O(N³) eigensolve.
    CplxMatrix coupled;
    if (out.channel == TdDftbChannel::singlet)
    {
        CplxMatrix kernel = xt::zeros<Cplx>({atoms, atoms});
        std::copy_n(gamma.row(0), kernel.size(), kernel.begin());
        coupled = linalg::c_mul(kernel, X);
    }
    else
    {
        coupled = X;
        for (int atom = 0; atom < atoms; ++atom)
        {
            for (int p = 0; p < n; ++p)
                coupled(atom, p) *= spin_w_ev[atom];
        }
    }
    auto omega = linalg::c_dagger_mul(X, coupled);
    omega *= 4 * out.coupling_scale;
    for (int p = 0; p < n; ++p)
        omega(p, p) += gaps[p] * gaps[p];
    solve_roots(out, omega, n_states);
    std::ranges::sort(gaps);
    gaps.resize(n_states);
    out.ks_gap_ev = std::move(gaps);
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
