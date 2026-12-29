/// @file cuda/minimize/cg.cu
/// @brief CG kernels: device-resident β and direction. The line search is
///        shared with L-BFGS.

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

/// @brief Reduce the numerator of β, ‖g_prev‖², and g·d_prev and ‖g‖² for the
///        descent check, in one pass.
template <bool FR>
__global__ void cg_dots(const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                        const mixed_t* __restrict__ g_prev, const mixed_t* __restrict__ d_prev, acc_t* __restrict__ pr,
                        const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    constexpr int count = 4;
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
            vals[0] += FR ? gc * gc : gc * (gc - gp);
            vals[2] += gc * static_cast<acc_t>(d_prev[c * n + i]);
            vals[3] += gc * gc;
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
        atomicAdd(&pr[3], out[2]);
        atomicAdd(&pr[4], out[3]);
    }
}

/// @brief β on the device, so the direction kernel chains off it without a
///        host round trip. Zero restarts along steepest descent.
template <bool FR>
__global__ void cg_beta(acc_t* __restrict__ pr, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if constexpr (FR)
    {
        pr[2] = ATV::minimizer::internal::fletcher_reeves_beta(pr[0], pr[1], pr[3]);
    }
    else
    {
        const acc_t beta = pr[1] > 0 ? fmax(static_cast<acc_t>(0), pr[0] / pr[1]) : static_cast<acc_t>(0);
        pr[2] = beta * pr[3] < pr[4] ? beta : static_cast<acc_t>(0);
    }
}

/// @brief d = −g + β·d_prev, and save the origin and its gradient. With
///        `fixed_step` the atoms also move by α0; otherwise the line search
///        moves them.
///
/// x_prev holds the reconstructed (primary + correction) coordinate, against
/// which the convergence check measures the displacement. The PBC wrap matches
/// the MD integrators (whole lattice vectors, FP64 Box) and counts the crossing
/// into the image flags. A faulted force is never consumed.
template <bool FR>
__global__ void cg_direction(Frame::Atoms a, mixed_t* __restrict__ x_prev, mixed_t* __restrict__ g_prev,
                             mixed_t* __restrict__ d_prev, const acc_t* __restrict__ pr, mixed_t alpha0,
                             bool fixed_step, ForceFault* fault, const long long* step_ptr, long long step,
                             cuda::Box box, const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if (!forces_consumable(fault, a.tag, step_ptr, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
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
    const mixed_t g[3] = {-decode_force<mixed_t, FR>(a.fx[i]), -decode_force<mixed_t, FR>(a.fy[i]),
                          -decode_force<mixed_t, FR>(a.fz[i])};
    mixed_t pos[3] = {load_position(a.x, a.x_corr, i), load_position(a.y, a.y_corr, i),
                      load_position(a.z, a.z_corr, i)};
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const mixed_t d = -g[c] + beta * d_prev[c * n + i];
        x_prev[c * n + i] = pos[c];
        g_prev[c * n + i] = g[c];
        d_prev[c * n + i] = d;
        pos[c] += alpha0 * d;
    }
    if (!fixed_step)
        return;
    box = box.current();
    box.wrap_position(pos[0], pos[1], pos[2], a.image ? a.image + 3 * i : nullptr);
    store_position(a.x, a.x_corr, i, pos[0]);
    store_position(a.y, a.y_corr, i, pos[1]);
    store_position(a.z, a.z_corr, i, pos[2]);
}

} // anonymous namespace

void CG::build(const BuildContext& ctx)
{
    n_ = ctx.frame.n_atoms();
    const size_t bytes3n = static_cast<size_t>(3) * n_ * sizeof(mixed_t);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_xprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_gprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_dprev_, bytes3n));
    const size_t bytes = 5 * sizeof(acc_t);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_pr_, bytes));
    // Zeroed g_prev/d_prev reproduce the CPU step-0 path: den = 0 → β = 0
    // → d = −g (steepest descent on the first moving step).
    ATV_CUDA_CHECK(cudaMemset(d_xprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_gprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_dprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_pr_, 0, bytes));
    if (searches_())
        search_.build(n_, rule_, {d_xprev_, d_gprev_, d_dprev_}, "cg_line_search_failed");

    step_ = 0;
    trace_.clear();
    conv_.build(n_);
}

void CG::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        // Measure and publish. The Verdict is the loop's, through its handlers.
        if (searches_())
            search_.resume(ctx);
        conv_.measure(ctx, d_xprev_, step_, trace_);
        if (searches_())
            search_.report(ctx);
        return;
    }
    if (ctx.at(ATV::minimizer::Phase::line_search))
    {
        if (searches_())
            search_.run(ctx);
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
        ATV_CUDA_CHECK(cudaMemsetAsync(d_pr_, 0, 5 * sizeof(acc_t), stream));
        cg_dots<FR><<<grid, block, shmem, stream>>>(a.fx, a.fy, a.fz, d_gprev_, d_dprev_, d_pr_, ctx.runtime.opt.fixed,
                                                    n, ctx.runtime.opt.enabled);
        cg_beta<FR><<<1, 1, 0, stream>>>(d_pr_, ctx.runtime.opt.enabled);
        cg_direction<FR><<<grid, block, 0, stream>>>(
            a, d_xprev_, d_gprev_, d_dprev_, d_pr_, static_cast<mixed_t>(alpha0_), !searches_(), frame.force_fault,
            ctx.runtime.device_step, ctx.step, ctx.runtime.host_box, ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
    };
    if (formula_ == ATV::minimizer::CGFormula::FletcherReeves)
    {
        update.operator()<true>();
    }
    else
    {
        update.operator()<false>();
    }
    if (searches_())
        search_.begin(ctx, nullptr, /*hold=*/false);

    ++step_;
}

void CG::destroy(const DestroyContext& /*ctx*/)
{
    if (searches_())
        search_.destroy();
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
