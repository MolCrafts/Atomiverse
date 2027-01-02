/// @file src/cpu/semiempirical/gfn2_predictor.cpp
/// @brief GFN2-xTB orbital rotation and thermal density response.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <array>

namespace ATV::cpu::semiempirical
{
/// First-order orbital rotation K_ji = c_jᵀ ΔH c_i / (ε_i − ε_j).
/// K is antisymmetric, so δP_ji = (f_i − f_j) K_ji in the reference
/// orbital basis. Equal occupations cancel even within a degenerate band.
/// Besides occupied-to-virtual mixing, rotate pairs into singles and
/// singles back into pairs, using the same ΔH C_occ in P. The extra work
/// for b pairs and u singles is O(n_ao b u), reusing the LAPACK workspace.
void GFN2::Evaluation::predict(Channel& channel, int occupied)
{
    auto& H = channel.fock;
    const auto& Cmat = channel.orbitals;
    const auto& eps_mo = channel.energies;
    using linalg::internal::gemm;
    for (std::size_t i = 0; i < H.size(); ++i)
        H.data()[i] -= channel.reference.data()[i];
    const double* occ = Cmat.data();
    double* rotation = m.work_.data();
    tiles([&](int i, int rows, int lo, int width) {
        gemm('N', 'N', rows, occupied, width, 1., &H(i, lo), n_ao, occ + lo, n_ao, 0., P.data() + i, n_ao);
    });
    if (width_eh > 0.)
    {
        thermal_response(channel);
        return;
    }
    // Apply each block to H using only unchanged columns of Cmat.
    std::copy_n(occ, U(occupied) * U(n_ao), H.data());
    const auto rotate = [&](int first, int count, int columns) {
        const double* target = occ + U(first) * U(n_ao);
        gemm('T', 'N', count, columns, n_ao, 1., target, n_ao, P.data(), n_ao, 0., rotation, count);
        for (int i = 0; i < columns; ++i)
        {
            for (int a = 0; a < count; ++a)
                rotation[U(i) * U(count) + U(a)] /= eps_mo(i) - eps_mo(first + a);
        }
        gemm('N', 'N', n_ao, columns, count, 1., target, n_ao, rotation, count, 1., H.data(), n_ao);
    };
    if (occupied < n_ao)
        rotate(occupied, n_ao - occupied, occupied);
    // Each separate channel has unit occupations.
    if (polarized())
        return;
    const int singles = occupied - n_paired;
    if (n_paired > 0 && singles > 0)
    {
        rotate(n_paired, singles, n_paired);
        gemm('N', 'T', n_ao, singles, n_paired, -1., occ, n_ao, rotation, singles, 1., H.data() + U(n_paired) * U(n_ao),
             n_ao);
    }
}

/// Linear response of the Fermi matrix at fixed electron count.
/// In the orbital basis δP_ij = f[ε_i,ε_j] (δH_ij − δμ δ_ij), with the
/// derivative replacing the divided difference at degeneracy. The trace
/// constraint fixes δμ. Only a trial uses this density, never the gradient.
void GFN2::Evaluation::thermal_response(Channel& channel)
{
    const auto& C = channel.orbitals;
    const auto& eps = channel.energies;
    auto& H = channel.fock;
    const auto& weights = channel.weights;
    const std::size_t first = &channel == &beta_channel ? 1 : 0;
    const std::size_t end = polarized() ? first + 1 : 2;
    double* lower = m.work_.data();
    const auto slope = [&](std::size_t spin, int i) {
        const double f = spin_occupations[spin][U(i)];
        return -f * (1. - f) / width_eh;
    };
    // P holds ΔH C. Project just the lower triangle in column panels.
    constexpr int panel = 128;
    std::array<double, 2> trace{};
    std::array<double, 2> susceptibility{};
    for (int j = 0; j < n_ao; j += panel)
    {
        const int count = std::min(n_ao - j, panel);
        linalg::internal::gemm('T', 'N', n_ao - j, count, n_ao, 1., &C(0, j), n_ao, &P(0, j), n_ao, 0.,
                               lower + U(j) * U(n_ao + 1), n_ao);
        for (int k = j; k < j + count; ++k)
        {
            double* column = lower + U(k) * U(n_ao);
            for (std::size_t spin = first; spin < end; ++spin)
            {
                const double df = slope(spin, k);
                trace[spin] += df * column[k];
                susceptibility[spin] += df;
            }
            for (int i = k + 1; i < n_ao; ++i)
            {
                const double gap = eps(i) - eps(k);
                if (gap < 1e-6 * width_eh)
                {
                    double derivative = 0.;
                    for (std::size_t spin = first; spin < end; ++spin)
                        derivative += 0.5 * (slope(spin, k) + slope(spin, i));
                    column[i] *= derivative;
                }
                else
                {
                    column[i] *= (weights[U(i)] - weights[U(k)]) / gap;
                }
            }
        }
    }
    // Each spin has its own chemical potential. A full or empty channel has zero response.
    std::array<double, 2> shifts{};
    for (std::size_t spin = first; spin < end; ++spin)
    {
        if (susceptibility[spin] != 0.)
            shifts[spin] = trace[spin] / susceptibility[spin];
    }
    // Store half the diagonal so C L Cᵀ plus its transpose gives P + δP.
    for (int i = 0; i < n_ao; ++i)
    {
        double& diag = lower[U(i) * U(n_ao + 1)];
        double response = weights[U(i)];
        for (std::size_t spin = first; spin < end; ++spin)
            response += slope(spin, i) * (diag - shifts[spin]);
        diag = 0.5 * response;
    }
    std::copy_n(C.data(), C.size(), H.data());
    const double one = 1.;
    dtrmm_("R", "L", "N", "N", &n_ao, &n_ao, &one, lower, &n_ao, H.data(), &n_ao);
}
} // namespace ATV::cpu::semiempirical
