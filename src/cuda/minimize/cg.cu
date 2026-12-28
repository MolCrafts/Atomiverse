/// @file cuda/minimize/cg.cu
/// @brief CG kernels: device-resident β + fused step.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::minimizer
{

namespace
{

/// @brief PR+ reduces g·(g−g_prev) and ‖g_prev‖². FR reduces ‖g‖²,
/// ‖g_prev‖² and g·d_prev in the same pass for its descent check.
template <bool FR>
__global__ void cg_dots(const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                        const mixed_t* __restrict__ g_prev, const mixed_t* __restrict__ d_prev, acc_t* __restrict__ pr,
                        const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    constexpr int count = FR ? 3 : 2;
    ::cuda::std::array<acc_t, count> vals{};
    if (i < n && (!fixed || !fixed[i]))
    {
        const mixed_t g[3] = {-decode_force<mixed_t, FR>(fx[i]), -decode_force<mixed_t, FR>(fy[i]),
                              -decode_force<mixed_t, FR>(fz[i])};
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const auto gc = static_cast<acc_t>(g[c]);
            const auto gp = static_cast<acc_t>(g_prev[c * n + i]);
            if constexpr (FR)
            {
                vals[0] += gc * gc;
                vals[2] += gc * static_cast<acc_t>(d_prev[c * n + i]);
            }
            else
            {
                vals[0] += gc * (gc - gp);
            }
            vals[1] += gp * gp;
        }
    }

    using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, count>, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage reduction;
    const auto out = Reduce(reduction).Reduce(vals, SumComponents<acc_t, count>{});
    if (threadIdx.x == 0)
    {
        atomicAdd(&pr[0], out[0]);
        atomicAdd(&pr[1], out[1]);
        if constexpr (FR)
            atomicAdd(&pr[3], out[2]);
    }
}

/// @brief β = max(0, num / den) if den > 0 else 0 — device-resident so
///        the step kernel chains off it without a host round-trip.
__global__ void pr_beta(acc_t* __restrict__ pr, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const acc_t num = pr[0];
    const acc_t den = pr[1];
    pr[2] = (den > static_cast<acc_t>(0)) ? fmax(static_cast<acc_t>(0), num / den) : static_cast<acc_t>(0);
}

__global__ void fr_beta(acc_t* pr, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    pr[2] = ATV::minimizer::internal::fletcher_reeves_beta(pr[0], pr[1], pr[3]);
}

/// @brief Fused CG step: d = −g + β·d_prev, save prev state, move, wrap.
///
/// Saves the PRE-step positions (reconstructed primary + correction, mixed_t)
/// into x_prev (the convergence check measures displacement against them)
/// and the current gradient / direction for the next iteration's β. PBC
/// wrap matches the MD integrators (whole lattice vectors, FP64 Box) and
/// counts the crossing into the image flags. CG has no rollback: the step is
/// always accepted. A faulted force is never consumed.
template <bool FR>
__global__ void cg_step(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z, pos_t* __restrict__ xc,
                        pos_t* __restrict__ yc, pos_t* __restrict__ zc, const fixed_t* __restrict__ fx,
                        const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz, mixed_t* __restrict__ x_prev,
                        mixed_t* __restrict__ g_prev, mixed_t* __restrict__ d_prev, const acc_t* __restrict__ pr,
                        mixed_t alpha0, ImageInt* __restrict__ image, ForceFault* fault,
                        const std::int64_t* __restrict__ tag, long long step, cuda::Box box,
                        const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if (!forces_consumable(fault, tag, step))
        return;
    box = box.current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    if (fixed && fixed[i])
    {
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            g_prev[c * n + i] = 0;
            d_prev[c * n + i] = 0;
        }
        return;
    }
    const auto beta = static_cast<mixed_t>(pr[2]);
    const mixed_t g[3] = {-decode_force<mixed_t, FR>(fx[i]), -decode_force<mixed_t, FR>(fy[i]),
                          -decode_force<mixed_t, FR>(fz[i])};
    mixed_t pos[3] = {load_position(x, xc, i), load_position(y, yc, i), load_position(z, zc, i)};
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const mixed_t d = -g[c] + beta * d_prev[c * n + i];
        x_prev[c * n + i] = pos[c];
        g_prev[c * n + i] = g[c];
        d_prev[c * n + i] = d;
        pos[c] += alpha0 * d;
    }

    box.wrap_position(pos[0], pos[1], pos[2], image ? image + 3 * i : nullptr);
    store_position(x, xc, i, pos[0]);
    store_position(y, yc, i, pos[1]);
    store_position(z, zc, i, pos[2]);
}

} // anonymous namespace

void CG::build(const BuildContext& ctx)
{
    n_ = ctx.frame.n_atoms();
    const size_t bytes3n = static_cast<size_t>(3) * n_ * sizeof(mixed_t);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_xprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_gprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_dprev_, bytes3n));
    const size_t bytes = (formula_ == ATV::minimizer::CGFormula::FletcherReeves ? 4 : 3) * sizeof(acc_t);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_pr_, bytes));
    // Zeroed g_prev/d_prev reproduce the CPU step-0 path: den = 0 → β = 0
    // → d = −g (steepest descent on the first moving step).
    ATV_CUDA_CHECK(cudaMemset(d_xprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_gprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_dprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_pr_, 0, bytes));

    step_ = 0;
    trace_.clear();
    conv_.build(n_);
}

void CG::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        // Measure and publish. The Verdict is the loop's, through its handlers.
        conv_.measure(ctx, d_xprev_, step_, trace_);
        return;
    }

    // ── Search direction (GPU-pure) ──────────────────
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    const int n = n_;
    int block = cuda::kDefaultBlock;
    int grid = cuda::grid_size(n);
    constexpr int shmem = 0;

    const auto& a = frame.atoms;
    auto update = [&]<bool FR> {
        ATV_CUDA_CHECK(cudaMemsetAsync(d_pr_, 0, (FR ? 4 : 2) * sizeof(acc_t), stream));
        cg_dots<FR><<<grid, block, shmem, stream>>>(a.fx, a.fy, a.fz, d_gprev_, d_dprev_, d_pr_, ctx.runtime.opt.fixed,
                                                    n, ctx.runtime.opt.enabled);
        if constexpr (FR)
        {
            fr_beta<<<1, 1, 0, stream>>>(d_pr_, ctx.runtime.opt.enabled);
        }
        else
        {
            pr_beta<<<1, 1, 0, stream>>>(d_pr_, ctx.runtime.opt.enabled);
        }
        cg_step<FR><<<grid, block, 0, stream>>>(a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.fx, a.fy, a.fz, d_xprev_,
                                                d_gprev_, d_dprev_, d_pr_, static_cast<mixed_t>(alpha0_), a.image,
                                                frame.force_fault, a.tag, ctx.step, ctx.runtime.host_box,
                                                ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
    };
    if (formula_ == ATV::minimizer::CGFormula::FletcherReeves)
    {
        update.operator()<true>();
    }
    else
    {
        update.operator()<false>();
    }

    ++step_;
}

void CG::destroy(const DestroyContext& /*ctx*/)
{
    cudaFree(d_xprev_);
    cudaFree(d_gprev_);
    cudaFree(d_dprev_);
    cudaFree(d_pr_);
    d_xprev_ = nullptr;
    d_gprev_ = nullptr;
    d_dprev_ = nullptr;
    d_pr_ = nullptr;
    conv_.destroy();
}

} // namespace ATV::cuda::minimizer
