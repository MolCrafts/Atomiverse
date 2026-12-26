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

// One block per retained parent. The caller reserves space for the parent,
// all singles and all ordered doubles, then sorts the emitted masks.
__device__ inline void emit_candidates(Occupation s, int n, int occ,
                                       const double* g, const double* maxima,
                                       double weight, double cutoff,
                                       Occupation* out) {
    __shared__ int used;
    if (!threadIdx.x) {
        out[0] = s;
        used = 1;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < n * n; p += blockDim.x) {
        int a = p / n, i = p % n;
        if (!(s >> i & 1) || (s >> a & 1) || weight * maxima[p] <= cutoff)
            continue;
        auto single = s ^ (Occupation{1} << a) ^ (Occupation{1} << i);
        out[atomicAdd(&used, 1)] = single;
        if (i >= occ || a < occ)
            continue;
        for (int j = 0; j < i; ++j)
            if (s >> j & 1)
                for (int b = a + 1; b < n; ++b)
                    if (!(s >> b & 1)
                        && 0.5 * fabs(g[(p * n + b) * n + j]) * weight > cutoff)
                        out[atomicAdd(&used, 1)] = single ^ (Occupation{1} << b)
                                                   ^ (Occupation{1} << j);
    }
}
} // namespace ATV::cuda::scf::internal
