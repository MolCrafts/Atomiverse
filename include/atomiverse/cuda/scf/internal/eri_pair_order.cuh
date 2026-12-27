#pragma once

#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include <memory>

namespace ATV::cuda::scf::internal {

// Owned by the outer method. Geometry updates replace the SCF cycle but
// reuse both sides of the radix sort and its temporary storage.
struct EriPairOrder {
    // Largest n with n^4 representable by the dense ERI kernel's int offsets.
    static constexpr int max_ao = 215;
    static constexpr int capacity = max_ao * (max_ao + 1) / 2;
    std::unique_ptr<double, decltype(&cudaFree)> keys{nullptr, cudaFree};
    std::unique_ptr<int, decltype(&cudaFree)> indices{nullptr, cudaFree};
    std::unique_ptr<void, decltype(&cudaFree)> scratch{nullptr, cudaFree};
    std::size_t bytes = 0;

    void reserve(void* stream);
};

} // namespace ATV::cuda::scf::internal
