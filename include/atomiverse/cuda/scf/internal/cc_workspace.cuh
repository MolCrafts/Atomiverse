/// @file cuda/scf/internal/cc_workspace.cuh
/// @brief Storage for canonical CCSD after validating 0 < occupied < n <= 215.
#pragma once

#include <algorithm>
#include <cstddef>

namespace ATV::cuda::scf::internal {

struct CcWorkspace {
    static constexpr std::size_t blas_bytes = 32u << 20;
    int capacity;
    std::size_t bytes;

    CcWorkspace(int n, int occupied, bool diis) {
        const std::size_t o = occupied, v = n - occupied;
        const auto s = o * v, d = s * s, len = s + d;
        const int n3 = n * n * n, n4 = n3 * n;
        // At most three contracted axes. Four cubic slabs per buffer
        // amortize launches while keeping packing scratch O(n^3).
        capacity = std::min(n4, 4 * n3);
        const auto iteration = 3ull * capacity + 3 * len + 6 * d
                               + std::max(d, o * o * s) + o * o + v * v + s
                               + o * o * o * o + v * v * v * v
                               + (diis ? 16 * len + 64 : 0);
        // Only the MO tensor survives the last AO rotation.
        bytes = blas_bytes
                + sizeof(double) * (n4 + std::max<std::size_t>(n4, iteration));
    }
};

} // namespace ATV::cuda::scf::internal
