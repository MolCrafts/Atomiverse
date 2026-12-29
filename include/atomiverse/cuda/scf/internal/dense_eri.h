#pragma once
#include <limits>
#include <stdexcept>

namespace ATV::cuda::scf
{
struct SCFWorkspace;
namespace internal
{
/// Fill the response reference's dense s/p tensor using pair self-integrals.
void launch_response_eri_sp(const SCFWorkspace& ws, void* stream);

// Dense ERI kernels use signed-int linear indices. Check before computing
// n*n or allocating; widening only the allocation would leave kernel overflow.
inline void require_dense_eri_index_range(int n)
{
    if (n <= 0 || n > std::numeric_limits<int>::max() / n / n / n)
    {
        throw std::invalid_argument("CUDA RHF: dense ERI requires nAO^4 within signed-int index range; "
                                    "reduce the basis or system size");
    }
}
} // namespace internal
} // namespace ATV::cuda::scf
