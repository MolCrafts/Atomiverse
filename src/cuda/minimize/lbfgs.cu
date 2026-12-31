/// @file cuda/minimize/lbfgs.cu
/// @brief L-BFGS kernels: device-resident two-loop recursion. The line search
///        and the convergence measurement are shared with CG.

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::minimizer
{

namespace
{

/// Device ring of correction pairs: ring position p (0 = oldest) holds
/// buffer `slot[(oldest + p) % memory]` of the (memory + 1)-buffer s/y
/// arrays; `spare` is the staging buffer the next candidate pair is written
/// to, swapped into the ring only when it passes the curvature test.
struct Ring
{
    int* state; ///< {n_stored, oldest, spare}.
    int* slot;  ///< Buffer of each ring position [memory].
    acc_t* rho; ///< 1 / (y·s) per buffer [memory + 1].
    acc_t* yy;  ///< y·y per buffer [memory + 1].
    int memory;
    __device__ int stored() const { return state[0]; }
    __device__ int buffer(int p) const { return slot[(state[1] + p) % memory]; }
};

/// Reduction slots of one iteration (zeroed by pack_xg).
constexpr int kYs = 0;
constexpr int kYy = 1;
constexpr int kDirMax = 2;
constexpr int kFirstPass = 3;

/// Sum `v` over the block into `out` (one atomic per block).
__device__ __forceinline__ void block_sum_into(acc_t v, acc_t* out)
{
    using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    const acc_t sum = Reduce(reduction).Sum(v);
    if (threadIdx.x == 0)
        atomicAdd(out, sum);
}

/// Max |v| over the block into `out`.
__device__ __forceinline__ void block_max_into(acc_t v, acc_t* out)
{
    using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    const acc_t m = Reduce(reduction).Reduce(v, ::cuda::maximum<>{});
    if (threadIdx.x == 0)
        ATV::cuda::atomic_max_nonneg(out, m);
}

/// @brief Pack reconstructed frame positions + decoded gradient (g = −F)
///        into planar mixed_t buffers; the first thread clears the
///        iteration's reduction slots.
__global__ void pack_xg(const pos_t* __restrict__ x, const pos_t* __restrict__ y, const pos_t* __restrict__ z,
                        const pos_t* __restrict__ xc, const pos_t* __restrict__ yc, const pos_t* __restrict__ zc,
                        const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                        mixed_t* __restrict__ xp, mixed_t* __restrict__ gp, acc_t* __restrict__ dots, int n_dots,
                        const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
    {
        for (int k = 0; k < n_dots; ++k)
            dots[k] = static_cast<acc_t>(0);
    }
    if (i >= n)
        return;
    // Zero both packed vectors. Their differences and every two-loop
    // update then stay zero on the fixed subspace.
    if (fixed && fixed[i])
    {
#pragma unroll
        for (int c = 0; c < 3; ++c)
            xp[c * n + i] = gp[c * n + i] = 0;
        return;
    }
    xp[i] = load_position(x, xc, i);
    xp[n + i] = load_position(y, yc, i);
    xp[2 * n + i] = load_position(z, zc, i);
    gp[i] = -decode_force<mixed_t>(fx[i]);
    gp[n + i] = -decode_force<mixed_t>(fy[i]);
    gp[2 * n + i] = -decode_force<mixed_t>(fz[i]);
}

/// @brief Candidate pair s = x − x_prev (min image), y = g − g_prev into the
///        spare buffers; y·s and y·y in one block collective.
__global__ void sy_dot(const mixed_t* __restrict__ xc, const mixed_t* __restrict__ gc,
                       const mixed_t* __restrict__ x_prev, const mixed_t* __restrict__ g_prev,
                       mixed_t* __restrict__ s_all, mixed_t* __restrict__ y_all, Ring ring, cuda::Box box,
                       acc_t* __restrict__ dots, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    box = box.current();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t n3 = 3 * static_cast<std::size_t>(n);
    mixed_t* s_slot = s_all + ring.state[2] * n3;
    mixed_t* y_slot = y_all + ring.state[2] * n3;
    ::cuda::std::array<acc_t, 2> mine = {static_cast<acc_t>(0), static_cast<acc_t>(0)};
    if (i < n)
    {
        mixed_t sx = xc[i] - x_prev[i];
        mixed_t sy = xc[n + i] - x_prev[n + i];
        mixed_t sz = xc[2 * n + i] - x_prev[2 * n + i];
        box.min_image(sx, sy, sz);
        const mixed_t sv[3] = {sx, sy, sz};
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const mixed_t yv = gc[c * n + i] - g_prev[c * n + i];
            s_slot[c * n + i] = sv[c];
            y_slot[c * n + i] = yv;
            mine[0] += static_cast<acc_t>(yv) * static_cast<acc_t>(sv[c]);
            mine[1] += static_cast<acc_t>(yv) * static_cast<acc_t>(yv);
        }
    }
    using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, 2>, kDefaultBlock>;
    __shared__ Reduce::TempStorage reduction;
    const auto out = Reduce(reduction).Reduce(mine, SumComponents<acc_t, 2>{});
    if (threadIdx.x == 0)
    {
        atomicAdd(&dots[kYs], out[0]);
        atomicAdd(&dots[kYy], out[1]);
    }
}

/// @brief Curvature test on the device: an accepted spare pair joins the
///        ring (evicting the oldest when full, whose buffer becomes the
///        spare); a rejected one leaves the stored history intact.
__global__ void ring_accept(Ring ring, const acc_t* __restrict__ dots, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const acc_t ys = dots[kYs];
    if (!(ys > static_cast<acc_t>(1e-10)))
        return;
    int& n_stored = ring.state[0];
    int& oldest = ring.state[1];
    int& spare = ring.state[2];
    const int fresh = spare;
    ring.rho[fresh] = static_cast<acc_t>(1) / ys;
    ring.yy[fresh] = dots[kYy];
    if (n_stored < ring.memory)
    {
        ring.slot[(oldest + n_stored) % ring.memory] = fresh;
        ++n_stored;
        spare = n_stored; // buffers 0..n_stored-1 are in use
    }
    else
    {
        spare = ring.slot[oldest];
        ring.slot[oldest] = fresh;
        oldest = (oldest + 1) % ring.memory;
    }
}

/// @brief q = g, plus the first backward inner product s_{n−1}·g (or, with
///        no stored pair, the step cap max|g|).
__global__ void q_init(const mixed_t* __restrict__ g, mixed_t* __restrict__ q, const mixed_t* __restrict__ s_all,
                       Ring ring, acc_t* __restrict__ dots, int n3, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int stored = ring.stored();
    const mixed_t gj = j < n3 ? g[j] : static_cast<mixed_t>(0);
    if (j < n3)
        q[j] = gj;
    if (stored > 0)
    {
        const mixed_t* s = s_all + static_cast<std::size_t>(ring.buffer(stored - 1)) * n3;
        block_sum_into(j < n3 ? static_cast<acc_t>(s[j]) * static_cast<acc_t>(gj) : static_cast<acc_t>(0),
                       &dots[kFirstPass + stored - 1]);
    }
    else
    {
        block_max_into(fabs(static_cast<acc_t>(gj)), &dots[kDirMax]);
    }
}

/// @brief Backward pass k: a_k = ρ_k (s_k·q), q −= a_k y_k, fused with the
///        next inner product s_{k−1}·q (or y_0·q after the last pass).
__global__ void backward_pass(mixed_t* __restrict__ q, const mixed_t* __restrict__ s_all,
                              const mixed_t* __restrict__ y_all, Ring ring, mixed_t* __restrict__ alpha, acc_t* dots,
                              int k, int n3, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if (k >= ring.stored())
        return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = ring.buffer(k);
    const auto a = static_cast<mixed_t>(ring.rho[b] * dots[kFirstPass + k]);
    if (j == 0)
        alpha[k] = a;
    const mixed_t* yk = y_all + static_cast<std::size_t>(b) * n3;
    mixed_t qj = 0;
    if (j < n3)
    {
        qj = q[j] - a * yk[j];
        q[j] = qj;
    }
    // Next: s_{k-1}·q into its backward slot, or y_0·q into forward slot 0.
    const mixed_t* next = k > 0 ? s_all + static_cast<std::size_t>(ring.buffer(k - 1)) * n3
                                : y_all + static_cast<std::size_t>(ring.buffer(0)) * n3;
    acc_t* out = k > 0 ? &dots[kFirstPass + k - 1] : &dots[kFirstPass + ring.memory];
    block_sum_into(j < n3 ? static_cast<acc_t>(next[j]) * static_cast<acc_t>(qj) : static_cast<acc_t>(0), out);
}

/// @brief Forward pass k: r += s_k (a_k − ρ_k y_k·r), with the initial
///        Hessian scaling r = γ q folded into pass 0 (γ = s·y / y·y of the
///        newest pair, 1 when y·y underflows), fused with the next inner
///        product y_{k+1}·r — or, after the last pass, the step cap max|r|.
__global__ void forward_pass(mixed_t* __restrict__ q, const mixed_t* __restrict__ s_all,
                             const mixed_t* __restrict__ y_all, Ring ring, const mixed_t* __restrict__ alpha,
                             acc_t* dots, int k, int n3, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const int stored = ring.stored();
    if (k >= stored)
        return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = ring.buffer(k);
    mixed_t gamma = 1;
    if (k == 0)
    {
        const int newest = ring.buffer(stored - 1);
        const acc_t y2 = ring.yy[newest];
        if (y2 > static_cast<acc_t>(1e-30))
            gamma = static_cast<mixed_t>(static_cast<acc_t>(1) / (ring.rho[newest] * y2));
    }
    const acc_t yr = dots[kFirstPass + ring.memory + k] * (k == 0 ? static_cast<acc_t>(gamma) : static_cast<acc_t>(1));
    const mixed_t coef = alpha[k] - static_cast<mixed_t>(ring.rho[b] * yr);
    const mixed_t* sk = s_all + static_cast<std::size_t>(b) * n3;
    mixed_t rj = 0;
    if (j < n3)
    {
        rj = (k == 0 ? gamma * q[j] : q[j]) + sk[j] * coef;
        q[j] = rj;
    }
    if (k + 1 < stored)
    {
        const mixed_t* yn = y_all + static_cast<std::size_t>(ring.buffer(k + 1)) * n3;
        block_sum_into(j < n3 ? static_cast<acc_t>(yn[j]) * static_cast<acc_t>(rj) : static_cast<acc_t>(0),
                       &dots[kFirstPass + ring.memory + k + 1]);
    }
    else
    {
        block_max_into(fabs(static_cast<acc_t>(rj)), &dots[kDirMax]);
    }
}

/// @brief Keep the origin, its gradient and the direction −r. With `fixed_step`
///        the atoms also move by α0, capped so that none moves more than 0.1
///        Angstrom; otherwise the line search moves them.
///
/// The direction was built from the decoded forces of this Frame, so a faulted
/// force is never consumed: the step and its history save are skipped.
__global__ void store_direction(Frame::Atoms a, const mixed_t* __restrict__ xc, const mixed_t* __restrict__ gc,
                                const mixed_t* __restrict__ r, mixed_t* __restrict__ dir, mixed_t* __restrict__ x_prev,
                                mixed_t* __restrict__ g_prev, const acc_t* __restrict__ dir_max, mixed_t alpha0,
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
    const auto dmax = static_cast<mixed_t>(fmax(*dir_max, static_cast<acc_t>(1e-20)));
    const mixed_t alpha = fmin(alpha0, static_cast<mixed_t>(0.1) / dmax);
    mixed_t pos[3];
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const int k = c * n + i;
        const mixed_t d = -r[k];
        dir[k] = d;
        x_prev[k] = xc[k];
        g_prev[k] = gc[k];
        pos[c] = xc[k] + alpha * d;
    }
    if (!fixed_step || (fixed && fixed[i]))
        return;
    box = box.current();
    box.wrap_position(pos[0], pos[1], pos[2], a.image ? a.image + 3 * i : nullptr);
    store_position(a.x, a.x_corr, i, pos[0]);
    store_position(a.y, a.y_corr, i, pos[1]);
    store_position(a.z, a.z_corr, i, pos[2]);
}

/// Enqueue directly on the default stream or inside an enclosing
/// capture; otherwise capture once into `ring` and replay.
template <class Enqueue>
void replay(GraphRing& ring, cudaStream_t stream, Enqueue&& enqueue)
{
#ifdef ATV_GPU_HIP
    enqueue();
#else
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (stream != nullptr)
        ATV_CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
    if (stream == nullptr || capturing != cudaStreamCaptureStatusNone)
    {
        enqueue();
        return;
    }
    if (!ring.ready())
    {
        ring.build([&](int) -> cudaGraph_t {
            cudaGraph_t graph = nullptr;
            ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            try
            {
                enqueue();
            }
            catch (...)
            {
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        });
    }
    ATV_CUDA_CHECK(ring.launch(stream));
#endif
}

} // anonymous namespace

void LBFGS::build(const BuildContext& ctx)
{
    if (memory_ <= 0 || rule_.budget <= 0 || !std::isfinite(alpha0_) || alpha0_ <= 0)
        throw std::invalid_argument("CUDA LBFGS requires a positive memory, step and trial budget");
    n_ = ctx.frame.n_atoms();
    n3_ = 3 * n_;
    const size_t bytes3n = static_cast<size_t>(n3_) * sizeof(mixed_t);

    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_x_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_g_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_xprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_gprev_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_q_, bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_dir_, bytes3n));
    // memory + 1 pair buffers: the ring plus the staging spare.
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_s_, static_cast<size_t>(memory_ + 1) * bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_y_, static_cast<size_t>(memory_ + 1) * bytes3n));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_alpha_, memory_ * sizeof(mixed_t)));
    n_dots_ = kFirstPass + 2 * memory_;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_dot_, n_dots_ * sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_ring_state_, (3 + memory_) * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(d_ring_state_, 0, (3 + memory_) * sizeof(int)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_rho_, 2 * (memory_ + 1) * sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMemset(d_rho_, 0, 2 * (memory_ + 1) * sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMemset(d_xprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_gprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_dir_, 0, bytes3n));
    if (searches_())
        search_.build(n_, rule_, {d_xprev_, d_gprev_, d_dir_}, "lbfgs_line_search_failed");
    for (auto& g : graphs_)
        g.reset();

    step_ = 0;
    has_prev_ = false;
    trace_.clear();
    conv_.build(n_);
}

void LBFGS::launch(const LaunchContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);

    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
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

    // ── Search direction phase ───────────────────────────────────────
    // One fixed launch sequence per history state (the device decides the
    // curvature test and the stored count), replayed as a graph: no
    // device-to-host exchange in the iteration.
    auto& frame = ctx.frame;
    const int n = n_;
    const int n3 = n3_;
    const int block = cuda::kDefaultBlock;
    const int grid = cuda::grid_size(n);
    const int grid3 = cuda::grid_size(n3);
    const auto& a = frame.atoms;
    const Ring ring{d_ring_state_, d_ring_state_ + 3, d_rho_, d_rho_ + memory_ + 1, memory_};
    const bool with_pair = has_prev_;
    auto enqueue = [&] {
        pack_xg<<<grid, block, 0, stream>>>(a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.fx, a.fy, a.fz, d_x_, d_g_,
                                            d_dot_, n_dots_, ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
        if (with_pair)
        {
            sy_dot<<<grid, block, 0, stream>>>(d_x_, d_g_, d_xprev_, d_gprev_, d_s_, d_y_, ring, ctx.runtime.host_box,
                                               d_dot_, n, ctx.runtime.opt.enabled);
            ring_accept<<<1, 1, 0, stream>>>(ring, d_dot_, ctx.runtime.opt.enabled);
        }
        q_init<<<grid3, block, 0, stream>>>(d_g_, d_q_, d_s_, ring, d_dot_, n3, ctx.runtime.opt.enabled);
        for (int k = memory_ - 1; k >= 0; --k)
        {
            backward_pass<<<grid3, block, 0, stream>>>(d_q_, d_s_, d_y_, ring, d_alpha_, d_dot_, k, n3,
                                                       ctx.runtime.opt.enabled);
        }
        for (int k = 0; k < memory_; ++k)
        {
            forward_pass<<<grid3, block, 0, stream>>>(d_q_, d_s_, d_y_, ring, d_alpha_, d_dot_, k, n3,
                                                      ctx.runtime.opt.enabled);
        }
        store_direction<<<grid, block, 0, stream>>>(
            a, d_x_, d_g_, d_q_, d_dir_, d_xprev_, d_gprev_, d_dot_ + kDirMax, static_cast<mixed_t>(alpha0_),
            !searches_(), frame.force_fault, ctx.runtime.device_step, static_cast<long long>(ctx.step),
            ctx.runtime.host_box, ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
        // A start whose force is roundoff stays for two measurements, which
        // gives the criterion its energy difference.
        if (searches_())
            search_.begin(ctx, d_ring_state_, /*hold=*/true);
    };
    // The default stream cannot be captured (component tests drive
    // the optimizer on it); an enclosing capture records the kernels itself.
    if (ctx.runtime.opt.batch)
    {
        enqueue();
    }
    else
    {
        replay(graphs_[with_pair ? 1 : 0], stream, enqueue);
    }
    ATV_CUDA_CHECK(cudaGetLastError());

    has_prev_ = true;
    ++step_;
}

void LBFGS::destroy(const DestroyContext& /*ctx*/)
{
    for (auto& g : graphs_)
        g.reset();
    if (searches_())
        search_.destroy();
    cudaFree(d_x_);
    cudaFree(d_g_);
    cudaFree(d_xprev_);
    cudaFree(d_gprev_);
    cudaFree(d_q_);
    cudaFree(d_dir_);
    cudaFree(d_s_);
    cudaFree(d_y_);
    cudaFree(d_alpha_);
    cudaFree(d_dot_);
    cudaFree(d_ring_state_);
    cudaFree(d_rho_);
    d_x_ = d_g_ = d_xprev_ = d_gprev_ = d_q_ = d_dir_ = nullptr;
    d_s_ = d_y_ = d_alpha_ = nullptr;
    d_dot_ = d_rho_ = nullptr;
    d_ring_state_ = nullptr;
    conv_.destroy();
}

} // namespace ATV::cuda::minimizer
