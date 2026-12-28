/// @file cuda/dynamics/init.cu
/// @brief MD velocity initialization and momentum control.

#include "atomiverse/core/units.h"
#include "atomiverse/core/velocity_create.h"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/init.cuh"
#include "atomiverse/cuda/dynamics/kinetic_energy.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <cstdint>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::md
{

// ── InitVelocity ─────────────────────────────────────────────────────

namespace
{

/// @brief v = draw · sigma, sigma = sqrt(kB*T / (mvv2e * m)), from the
///        host draw (`ATV::md::velocity_create_draws`, the CPU one).
__global__ void scale_velocities(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                                 const mixed_t* __restrict__ mass, const double* __restrict__ draws,
                                 mixed_t kbt_over_mvv2e, const int* __restrict__ n_ptr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *n_ptr)
        return;
    // A virtual site moves with its parents and has no velocity.
    const mixed_t sigma = mass[i] > 0 ? sqrt(kbt_over_mvv2e / mass[i]) : static_cast<mixed_t>(0);
    vx[i] = static_cast<mixed_t>(draws[3 * i]) * sigma;
    vy[i] = static_cast<mixed_t>(draws[3 * i + 1]) * sigma;
    vz[i] = static_cast<mixed_t>(draws[3 * i + 2]) * sigma;
}

/// @brief CUB block sum of momentum/mass, one atomic per component/block.
__global__ void accumulate_momentum(const mixed_t* __restrict__ vx, const mixed_t* __restrict__ vy,
                                    const mixed_t* __restrict__ vz, const mixed_t* __restrict__ mass,
                                    acc_t* __restrict__ px, acc_t* __restrict__ py, acc_t* __restrict__ pz,
                                    acc_t* __restrict__ total_mass, const int* __restrict__ n_ptr)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    using Values = ::cuda::std::array<acc_t, 4>;
    using Reduce = cub::BlockReduce<Values, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    Values values{};
    if (i < *n_ptr)
    {
        const auto m = static_cast<acc_t>(mass[i]);
        values = {m * static_cast<acc_t>(vx[i]), m * static_cast<acc_t>(vy[i]), m * static_cast<acc_t>(vz[i]), m};
    }
    const auto sum = Reduce(reduction).Reduce(values, SumComponents<acc_t, 4>{});
    if (threadIdx.x == 0)
    {
        atomicAdd(px, sum[0]);
        atomicAdd(py, sum[1]);
        atomicAdd(pz, sum[2]);
        atomicAdd(total_mass, sum[3]);
    }
}

/// @brief Subtract center-of-mass velocity from all atoms (host-provided v_cm).
__global__ void remove_com(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz, acc_t vcm_x,
                           acc_t vcm_y, acc_t vcm_z, const int* __restrict__ n_ptr)
{

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *n_ptr)
        return;

    vx[i] -= static_cast<mixed_t>(vcm_x);
    vy[i] -= static_cast<mixed_t>(vcm_y);
    vz[i] -= static_cast<mixed_t>(vcm_z);
}

/// @brief Subtract COM velocity computed from device-resident
///        `scratch = {Σ m·v_x, Σ m·v_y, Σ m·v_z, Σ m}` (4 acc_t words).
///
/// Pure GPU — replaces the D2H + sync + host-divide + H2D-as-arg pattern
/// used by the build()-time path with a single per-atom division. Cost:
/// 3 FP64 divisions per atom (~60 cycles total on Hopper), dwarfed by the
/// surrounding atomic-accumulate cost. Used by `ZeroMomentum::launch()`
/// to keep the hot path GPU-pure (`docs/developer/project-contract.md ## Architecture § CUDA
/// execution model` "launch() must be GPU-pure" rule).
///
/// Each thread reads the 4-word scratch as broadcast — coalesced across
/// the whole grid, served from L1 after the first warp.
__global__ void remove_com_from_scratch(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                                        const acc_t* __restrict__ scratch_pM, const int* __restrict__ n_ptr,
                                        const ForceFault* fault)
{

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *n_ptr || state_frozen(fault))
        return;

    acc_t M = scratch_pM[3];
    if (!(M > static_cast<acc_t>(0))) // zero or NaN: no-op
        return;

    acc_t inv_M = static_cast<acc_t>(1) / M;
    acc_t vcm_x = scratch_pM[0] * inv_M;
    acc_t vcm_y = scratch_pM[1] * inv_M;
    acc_t vcm_z = scratch_pM[2] * inv_M;

    vx[i] -= static_cast<mixed_t>(vcm_x);
    vy[i] -= static_cast<mixed_t>(vcm_y);
    vz[i] -= static_cast<mixed_t>(vcm_z);
}

} // anonymous namespace

void InitVelocity::check_frame(const cpu::Frame& frame, int massless_sites) const
{
    cpu::md::internal::require_masses(frame, massless_sites, "InitVelocity");
}

void InitVelocity::build(const BuildContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    int n = ctx.frame.n_atoms();
    if (n == 0)
        return;

    int block = cuda::kDefaultBlock;
    int grid = cuda::grid_size(n);

    // sigma^2 = kB * T / (mvv2e * m)  =>  pass kB*T/mvv2e as common factor
    const auto kbt_over_mvv2e = static_cast<mixed_t>(ctx.runtime.units.boltzmann_constant() * temperature_ /
                                                     ctx.runtime.units.kinetic_energy.scale());

    // 1. The CPU draw (Gaussian, by tag) on the host, scaled on the device.
    std::vector<std::int64_t> tags(static_cast<std::size_t>(n));
    ATV_CUDA_CHECK(cudaMemcpyAsync(tags.data(), frame.atoms.tag, tags.size() * sizeof(std::int64_t),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::mt19937 rng(seed_);
    const std::vector<double> draws =
        ATV::md::velocity_create_draws(rng, ATV::md::VelocityDist::gaussian, tags.data(), n);
    double* d_draws = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_draws, draws.size() * sizeof(double)));
    std::unique_ptr<double, decltype(&cudaFree)> draws_guard(d_draws, cudaFree);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_draws, draws.data(), draws.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    scale_velocities<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, frame.atoms.mass,
                                                 d_draws, kbt_over_mvv2e, frame.atoms.d_size);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));

    // 2. Compute total momentum + total mass
    acc_t* d_px = nullptr;
    acc_t* d_py = nullptr;
    acc_t* d_pz = nullptr;
    acc_t* d_M = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_px, sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_py, sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_pz, sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_M, sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_px, 0, sizeof(acc_t), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_py, 0, sizeof(acc_t), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_pz, 0, sizeof(acc_t), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_M, 0, sizeof(acc_t), stream));

    accumulate_momentum<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, frame.atoms.mass,
                                                    d_px, d_py, d_pz, d_M, frame.atoms.d_size);

    // 3. D2H momentum + mass (build-time D2H allowed)
    acc_t px = 0;
    acc_t py = 0;
    acc_t pz = 0;
    acc_t M = 0;
    cudaStreamSynchronize(stream);
    ATV_CUDA_CHECK(cudaMemcpy(&px, d_px, sizeof(acc_t), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&py, d_py, sizeof(acc_t), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&pz, d_pz, sizeof(acc_t), cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&M, d_M, sizeof(acc_t), cudaMemcpyDeviceToHost));

    cudaFree(d_px);
    cudaFree(d_py);
    cudaFree(d_pz);
    cudaFree(d_M);

    // 4. Remove center-of-mass velocity
    if (M > static_cast<acc_t>(0))
    {
        acc_t vcm_x = px / M;
        acc_t vcm_y = py / M;
        acc_t vcm_z = pz / M;
        remove_com<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, vcm_x, vcm_y, vcm_z,
                                               frame.atoms.d_size);
        cudaStreamSynchronize(stream);
    }
    // Match the CPU recipe: the random draw is followed by exact thermal
    // rescaling with the backend's published global DOF. Reuse the existing
    // fused CUB kinetic reduction and cuBLAS vector scaling.
    if (ctx.runtime.md.n_dof_global > 0)
    {
        ATV_CUDA_CHECK(cudaMemsetAsync(&frame.scalars->kinetic, 0, sizeof(double), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(frame.scalars->stress_kinetic, 0, 6 * sizeof(double), stream));
        KineticEnergy kinetic;
        kinetic.launch({ctx.runtime, frame, slot_of(ATV::md::Phase::end_of_step), 0});
        double ke = 0;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&ke, &frame.scalars->kinetic, sizeof(double), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ke > 0)
        {
            const auto factor =
                static_cast<mixed_t>(sqrt(temperature_ * static_cast<double>(ctx.runtime.md.n_dof_global) *
                                          ctx.runtime.units.boltzmann_constant() / (2 * ke)));
            cublasHandle_t handle = nullptr;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("InitVelocity: cublasCreate failed");
            std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)> guard(handle,
                                                                                                   cublasDestroy);
            if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("InitVelocity: cublasSetStream failed");
            auto scale = [&]<typename T>(T* values, const T* alpha) {
                if constexpr (std::is_same_v<T, double>)
                {
                    return cublasDscal(handle, n, alpha, values, 1);
                }
                else
                {
                    return cublasSscal(handle, n, alpha, values, 1);
                }
            };
            for (auto* values : {frame.atoms.vx, frame.atoms.vy, frame.atoms.vz})
            {
                if (scale(values, &factor) != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("InitVelocity: cuBLAS scaling failed");
            }
            ATV_CUDA_CHECK(cudaMemsetAsync(&frame.scalars->kinetic, 0, sizeof(double), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(frame.scalars->stress_kinetic, 0, 6 * sizeof(double), stream));
            kinetic.launch({ctx.runtime, frame, slot_of(ATV::md::Phase::end_of_step), 0});
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void InitVelocity::launch(const LaunchContext& /*ctx*/)
{
    // No-op: velocities initialized once in build().
}

// ── ZeroMomentum ────────────────────────────────────────────────────
//
// CUDA sibling of `cpu::md::ZeroLinearMomentum`. Drops the net COM
// linear momentum every `freq` `end_of_step` invocations. Same kernels
// as `InitVelocity::build`'s helpers (`accumulate_momentum`,
// `remove_com` in the anonymous namespace above) — they are file-local
// reductions reused here for the same `Σ m v_α + Σ m → broadcast v_cm
// → subtract` flow.

void ZeroMomentum::build(const BuildContext& /*ctx*/)
{
    // 4 contiguous acc_t = {Σ mv_x, Σ mv_y, Σ mv_z, Σ m}. One alloc per
    // component instance; preserved across launches.
    acc_t* scratch = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch, 4 * sizeof(acc_t)));
    d_scratch_ = scratch;
}

void ZeroMomentum::launch(const LaunchContext& ctx)
{
    // Frequency gate matches `cpu::md::ZeroLinearMomentum`: skip every
    // step that is not a multiple of `freq_`. step counter is local so
    // a shared lvalue ZeroMomentum can be re-registered into successive
    // per-stage drivers without the gate getting confused by out-of-band
    // step indices.
    if (step_++ % freq_ != 0)
        return;

    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    int n = frame.n_atoms();
    if (n <= 0)
        return;

    int block = cuda::kDefaultBlock;
    int grid = cuda::grid_size(n);
    auto* scratch = static_cast<acc_t*>(d_scratch_);
    acc_t* d_px = scratch + 0;
    acc_t* d_py = scratch + 1;
    acc_t* d_pz = scratch + 2;
    acc_t* d_M = scratch + 3;

    // 1. Zero the 4 accumulator words on the compute stream.
    ATV_CUDA_CHECK(cudaMemsetAsync(scratch, 0, 4 * sizeof(acc_t), stream));

    // 2. CUB sums of m_i v_i (3 axes) + m_i. Reusing the
    //    same kernel as InitVelocity::build (anonymous-namespace helper
    //    declared earlier in this file).
    accumulate_momentum<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, frame.atoms.mass,
                                                    d_px, d_py, d_pz, d_M, frame.atoms.d_size);

    // 3. On-device v_cm broadcast — reads the 4-word scratch, computes
    //    v_cm = Σmv/Σm, subtracts. No D2H, no sync — keeps launch()
    //    GPU-pure per the docs/developer/project-contract.md "## Architecture § CUDA execution
    //    model" contract (cuda-md-review-cleanup-03-launch-purity).
    //    The previous host-divide + H2D-as-arg pattern was the last
    //    `cudaStreamSynchronize` on the MD hot path; this rewrite
    //    eliminates it. For multi-rank operation a single-GPU range
    //    (umbrella scope decision §1) means no MPI_Allreduce is needed;
    //    device-local sums are already the global sums.
    remove_com_from_scratch<<<grid, block, 0, stream>>>(frame.atoms.vx, frame.atoms.vy, frame.atoms.vz, scratch,
                                                        frame.atoms.d_size, frame.force_fault);
}

void ZeroMomentum::destroy(const DestroyContext& /*ctx*/)
{
    if (d_scratch_)
    {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
}

} // namespace ATV::cuda::md
