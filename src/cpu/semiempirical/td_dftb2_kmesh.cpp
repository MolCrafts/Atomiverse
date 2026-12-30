/// @file src/cpu/semiempirical/td_dftb2_kmesh.cpp
/// @brief Weighted q=0 extension of Niehaus et al., Phys. Rev. B 63, 085108 (2001).
#include "td_dftb2_kmesh.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include <xtensor/views/xview.hpp>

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
    out.pair_k_frac.resize(3 * static_cast<std::size_t>(n));
    out.pair_k_weight.resize(n);
    // Each k repeats the same contiguous frontier window. Applying S to only
    // those B columns costs O(M²B) for M basis functions.
    const int first_band = out.pair_occ.front();
    const int end_band = out.pair_virt.back() + 1;
    int first = 0;
    for (std::size_t k = 0; k < gs.kpts.size(); ++k)
    {
        const auto& point = gs.kpts[k];
        const auto& C = orbitals.coefficients[k];
        const auto& S = orbitals.overlap[k];
        const auto SC = first_band == 0 && end_band == ao0.back()
                            ? linalg::c_mul(S, C)
                            : linalg::c_mul(S, xt::view(C, xt::all(), xt::range(first_band, end_band)));
        const auto& eps = orbitals.energies_ev[k];
        // A regular mesh assigns 1/N to a single point and 2/N only to a
        // folded pair. Restore both columns, including the dark combination.
        const int copies = static_cast<int>(std::lround(point.weight * nk));
        if ((copies != 1 && copies != 2) || first + copies * pairs_per_k > n)
            throw std::runtime_error("DFTB2::td_casida: inconsistent folded mesh weight");
        const double weight = point.weight / copies;
        for (int p = first; p < first + pairs_per_k; ++p)
        {
            const int i = out.pair_occ[p];
            const int a = out.pair_virt[p];
            const double gap = eps[a] - eps[i];
            if (!(gap > 0) || !std::isfinite(gap))
                throw std::runtime_error("DFTB2::td_casida: invalid vertical gap");
            const double scale = std::sqrt(weight * gap);
            Cplx sum = 0;
            const int partner = p + pairs_per_k;
            for (int atom = 0; atom < atoms; ++atom)
            {
                Cplx q = 0;
                for (int mu = ao0[atom]; mu < ao0[atom + 1]; ++mu)
                {
                    q += 0.5 *
                         (std::conj(C(mu, i)) * SC(mu, a - first_band) + std::conj(SC(mu, i - first_band)) * C(mu, a));
                }
                sum += q;
                out.bloch_transition_charge[static_cast<std::size_t>(p) * atoms + atom] = q;
                X(atom, p) = scale * q;
                if (copies == 2)
                {
                    out.bloch_transition_charge[static_cast<std::size_t>(partner) * atoms + atom] = std::conj(q);
                    X(atom, partner) = std::conj(X(atom, p));
                }
            }
            if (!(std::abs(sum) <= 1e-9))
                throw std::runtime_error("DFTB2::td_casida: non-neutral transition charge");

            for (int copy = 0; copy < copies; ++copy)
            {
                const int column = p + copy * pairs_per_k;
                gaps[column] = gap;
                out.pair_k_weight[column] = weight;
                for (int axis = 0; axis < 3; ++axis)
                {
                    const double f = point.frac[axis];
                    out.pair_k_frac[3 * column + axis] = copy && f != 0.5 ? -f : f;
                }
            }
        }
        first += copies * pairs_per_k;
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
