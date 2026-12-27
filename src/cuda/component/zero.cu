#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstddef>
namespace ATV::cuda {
namespace {
__global__ void clear_forces(fixed_t* forces, std::size_t rows,
                             const int* enabled) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (*enabled && i < rows)
        forces[i] = fixed_t{};
}

__global__ void clear_scalars(unsigned char* base, std::size_t bytes,
                              const int* enabled) {
    if (*enabled)
        for (std::size_t i = threadIdx.x; i < bytes; i += blockDim.x)
            base[i] = 0;
}
} // namespace

// ── Zero initializers ────────────────────────────────────────────────

void ZeroForces::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    const int n = frame.n_atoms();
    if (n > 0) {
        // fx|fy|fz is one block of stride capacity: clear through fz[n).
        const std::size_t rows =
            2 * static_cast<std::size_t>(frame.capacity()) + n;
        if (const int* enabled = ctx.runtime.opt.enabled) {
            clear_forces<<<(rows + kDefaultBlock - 1) / kDefaultBlock,
                           kDefaultBlock, 0, stream>>>(frame.atoms.fx, rows,
                                                       enabled);
            return;
        }
        ATV_CUDA_CHECK(
            cudaMemsetAsync(frame.atoms.fx, 0, rows * sizeof(fixed_t), stream));
    }
}

void ZeroEnergy::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    // The total and every per-term energy (pair .. improper).
    if (const int* enabled = ctx.runtime.opt.enabled) {
        clear_scalars<<<1, kDefaultBlock, 0, stream>>>(
            reinterpret_cast<unsigned char*>(&frame.scalars->energy),
            offsetof(SystemScalars, kinetic) - offsetof(SystemScalars, energy),
            enabled);
        return;
    }
    cudaMemsetAsync(&frame.scalars->energy, 0,
                    offsetof(SystemScalars, kinetic)
                        - offsetof(SystemScalars, energy),
                    stream);
}

void ZeroStress::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    // Without this clear, force kernels (LJ + bond/angle/dihedral)
    // accumulate virial across steps and `NoseHooverNH` reads runaway
    // pressure.
    if (const int* enabled = ctx.runtime.opt.enabled) {
        clear_scalars<<<1, kDefaultBlock, 0, stream>>>(
            reinterpret_cast<unsigned char*>(&frame.scalars->stress[0]),
            6 * sizeof(double), enabled);
        return;
    }
    cudaMemsetAsync(&frame.scalars->stress[0], 0, 6 * sizeof(double), stream);
}

void ZeroScalars::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    // Every per-step scalar; the persistent thermostat bath energy is the
    // last member and is kept (it accumulates over the whole trajectory).
    cudaMemsetAsync(ctx.frame.scalars, 0,
                    offsetof(SystemScalars, thermostat_energy), stream);
}

} // namespace ATV::cuda
