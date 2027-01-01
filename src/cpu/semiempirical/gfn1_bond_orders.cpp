/// @file src/cpu/semiempirical/gfn1_bond_orders.cpp
/// @brief GFN1 bond orders from the converged density.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "gfn1_workspace.h"

#include <algorithm>

namespace ATV::cpu::semiempirical
{
// Mayer extension of the Wiberg index. Reduce the AO matrix
// (PS) .* (PS)^T by atom, including entries beyond the support of S.
// After the gradient, H0 and W are available as scratch matrices.
void GFN1::Workspace::ThermalScc::bond_orders(std::span<double> orders)
{
    using linalg::internal::gemm;
    const int n = sys.n_ao;
    const std::size_t atoms = sys.n_at;
    auto& ps = sys.H0;
    std::ranges::fill(orders, 0.);
    const auto accumulate = [&](const linalg::RealMatrix& density) {
        // Restrict the contraction index to the measured overlap band.
        const int block = overlap_band == n - 1 ? n : 128;
        for (int j = 0; j < n; j += block)
        {
            const int width = std::min(block, n - j);
            const int first = std::max(0, j - overlap_band);
            const int end = std::min(n, j + width + overlap_band);
            gemm('N', 'N', n, width, end - first, 1., &density(0, first), n, &sys.S(first, j), n, 0., &ps(0, j), n);
        }
        for (int mu = 0; mu < n; ++mu)
        {
            const auto a = ao_atom[mu];
            for (int nu = 0; nu < mu; ++nu)
            {
                const auto b = ao_atom[nu];
                if (a == b)
                    continue;
                const double term = ps(mu, nu) * ps(nu, mu);
                orders[a * atoms + b] += term;
                orders[b * atoms + a] += term;
            }
        }
    };
    accumulate(out.P);
    if (sys.unpaired)
    {
        // P = P_alpha + P_beta. Adding the spin-density contraction
        // gives twice the sum of the two separate spin contractions.
        const int active = filling->active_columns();
        for (int j = 0; j < active; ++j)
        {
            const double spin = filling->spin_occupation(j);
            for (int i = 0; i < n; ++i)
                ps(i, j) = spin * H(i, j);
        }
        gemm('N', 'T', n, n, active, 1., ps.data(), n, H.data(), n, 0., out.W.data(), n);
        accumulate(out.W);
    }
}

} // namespace ATV::cpu::semiempirical
