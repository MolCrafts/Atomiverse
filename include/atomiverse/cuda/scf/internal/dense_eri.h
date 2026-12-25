#pragma once
#include <limits>
#include <stdexcept>

namespace ATV::cuda::scf::internal {
// Dense ERI kernels use signed-int linear indices. Check before computing
// n*n or allocating; widening only the allocation would leave kernel overflow.
inline void require_dense_eri_index_range(int n) {
    if (n <= 0 || n > std::numeric_limits<int>::max() / n / n / n)
        throw std::invalid_argument(
            "CUDA RHF: dense ERI requires nAO^4 within signed-int index range; "
            "reduce the basis or system size");
}
} // namespace ATV::cuda::scf::internal
