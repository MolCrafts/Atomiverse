#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstddef>
namespace ATV::cuda {
// ── Zero initializers ────────────────────────────────────────────────

void ZeroForces::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    const int n = frame.n_atoms();
    if (n > 0) {
        // fx|fy|fz is one block of stride capacity: clear through fz[n).
        const std::size_t rows =
            2 * static_cast<std::size_t>(frame.capacity()) + n;
        ATV_CUDA_CHECK(
            cudaMemsetAsync(frame.atoms.fx, 0, rows * sizeof(fixed_t), stream));
    }
}

void ZeroEnergy::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    // The total and every per-term energy (pair .. improper).
    ATV_CUDA_CHECK(cudaMemsetAsync(&frame.scalars->energy, 0,
                                   offsetof(SystemScalars, kinetic)
                                       - offsetof(SystemScalars, energy),
                                   stream));
}

void ZeroStress::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    // Without this clear, force kernels (LJ + bond/angle/dihedral)
    // accumulate virial across steps and `NoseHooverNH` reads runaway
    // pressure.
    ATV_CUDA_CHECK(cudaMemsetAsync(&frame.scalars->stress[0], 0,
                                   6 * sizeof(double), stream));
}

void ZeroScalars::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    // Every per-step scalar; the persistent thermostat bath energy is the
    // last member and is kept (it accumulates over the whole trajectory).
    ATV_CUDA_CHECK(cudaMemsetAsync(ctx.frame.scalars, 0,
                                   offsetof(SystemScalars, thermostat_energy),
                                   stream));
}

} // namespace ATV::cuda
