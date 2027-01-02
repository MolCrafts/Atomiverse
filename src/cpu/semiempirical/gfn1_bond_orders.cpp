/// @file src/cpu/semiempirical/gfn1_bond_orders.cpp
/// @brief GFN1 bond orders from the converged density.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "gfn1_workspace.h"
#include "xtb_bond_orders.h"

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
        internal::accumulate_wiberg(ps, sys, orders);
    };
    accumulate(out.P);
    if (sys.unpaired)
    {
        internal::spin_density(*filling, H, ps, out.W);
        accumulate(out.W);
    }
}

} // namespace ATV::cpu::semiempirical
