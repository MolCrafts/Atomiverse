#pragma once
#include "atomiverse/cuda/frame/precision.cuh"
namespace ATV::cuda::internal {
/// @brief Fixed-point charge-mesh scale [1 / e]: 2^44.
///
/// Integer addition makes the deposited mesh independent of atomic order
/// within range. Subsequent FFT and reductions retain floating-point error.
/// Each rounded contribution differs by at most 2^-45 elementary charges.
constexpr double kMeshFixedScale = 17592186044416.0; // 2^44

/// @brief Encode one mesh contribution and add it to the fixed-point mesh.
__device__ __forceinline__ void add_to_mesh(unsigned long long* site,
                                            double value, ForceFault* fault,
                                            int row) {
    const double scaled = value * kMeshFixedScale;
    if (!(scaled < 0x1p63 && scaled >= -0x1p63)) {
        raise_force_fault(fault, ForceFault::kAccumulation, row);
        return;
    }
    const auto encoded = static_cast<unsigned long long>(llrint(scaled));
    const unsigned long long old = atomicAdd(site, encoded);
    long long sum;
    if (!force_codec::sum_word(static_cast<long long>(old),
                               static_cast<long long>(encoded), sum))
        raise_force_fault(fault, ForceFault::kAccumulation, row);
}

} // namespace ATV::cuda::internal
