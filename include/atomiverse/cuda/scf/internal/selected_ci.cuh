#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace ATV::cuda::scf::internal {
using Occupation = std::uint64_t;

// One excitation between distinct orbitals. Count occupied intervening bits.
__device__ inline int excitation_sign(Occupation s, int i, int a) {
    const auto between =
        ((Occupation{1} << max(i, a)) - 1) ^ ((Occupation{2} << min(i, a)) - 1);
    return 1 - 2 * (__popcll(s & between) & 1);
}
} // namespace ATV::cuda::scf::internal
