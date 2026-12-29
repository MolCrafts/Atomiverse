#ifdef ATV_GPU_HIP
#include <atomic>
#include <chrono>
#include <thread>
#endif

/// @file cuda/minimize/lbfgs.cu
/// @brief L-BFGS kernels: device-resident two-loop recursion, device-side
///        Armijo line search, multi-criteria convergence via the shared
///        ConvCheck.

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::minimizer
{

namespace
{

/// @brief PBC wrap (whole lattice vectors, FP64 cell) + split store shared
///        by the step/rollback kernels; writes primary and correction columns
///        and counts the removed lattice translation into `image` (atom i's
///        three flags; null when the Frame carries none).
__device__ __forceinline__ void wrap_store(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z,
                                           pos_t* __restrict__ xc, pos_t* __restrict__ yc, pos_t* __restrict__ zc,
                                           ImageInt* image, int i, const mixed_t pos[3], const cuda::Box& box)
{
    mixed_t px = pos[0];
    mixed_t py = pos[1];
    mixed_t pz = pos[2];
    box.wrap_position(px, py, pz, image);
    store_position(x, xc, i, px);
    store_position(y, yc, i, py);
    store_position(z, zc, i, pz);
}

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
///        iteration's reduction slots and parks the origin energy.
__global__ void pack_xg(const pos_t* __restrict__ x, const pos_t* __restrict__ y, const pos_t* __restrict__ z,
                        const pos_t* __restrict__ xc, const pos_t* __restrict__ yc, const pos_t* __restrict__ zc,
                        const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                        mixed_t* __restrict__ xp, mixed_t* __restrict__ gp, acc_t* __restrict__ dots, int n_dots,
                        acc_t* __restrict__ ls, const acc_t* __restrict__ energy, const int* __restrict__ fixed, int n,
                        const int* enabled)
{
    if (enabled && !*enabled)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
    {
        for (int k = 0; k < n_dots; ++k)
            dots[k] = static_cast<acc_t>(0);
        ls[1] = static_cast<acc_t>(0);
        ls[2] = *energy; // line-search origin energy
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

/// @brief Apply the L-BFGS step: direction = −r, α capped so no atom
///        moves more than 0.1 Angstrom; saves prev state, moves, wraps.
///
/// Thread (0,0) parks the applied α in ls[0]; every block adds its g·d to
/// ls[1] for the line search. The direction was built from the decoded
/// forces of this Frame, so a faulted force is never consumed: the step
/// (and its history save) is skipped.
__global__ void apply_step(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z,
                           pos_t* __restrict__ xcorr, pos_t* __restrict__ ycorr, pos_t* __restrict__ zcorr,
                           const mixed_t* __restrict__ xc, const mixed_t* __restrict__ gc,
                           const mixed_t* __restrict__ r, mixed_t* __restrict__ dir, mixed_t* __restrict__ x_prev,
                           mixed_t* __restrict__ g_prev, ImageInt* __restrict__ image,
                           ImageInt* __restrict__ image_prev, const acc_t* __restrict__ dir_max, mixed_t alpha0,
                           acc_t* __restrict__ ls, bool line_search, ForceFault* fault,
                           const std::int64_t* __restrict__ tag, const long long* step_ptr, long long step,
                           cuda::Box box, const int* __restrict__ fixed, int n, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if (!forces_consumable(fault, tag, step_ptr, step))
        return;
    box = box.current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    const auto dmax = static_cast<mixed_t>(fmax(*dir_max, static_cast<acc_t>(1e-20)));
    const mixed_t alpha = fmin(alpha0, static_cast<mixed_t>(0.1) / dmax);
    if (i == 0)
        ls[0] = static_cast<acc_t>(alpha);

    acc_t gd = 0;
    if (i < n && (!fixed || !fixed[i]))
    {
        mixed_t pos[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            const mixed_t d = -r[c * n + i];
            dir[c * n + i] = d;
            x_prev[c * n + i] = xc[c * n + i];
            g_prev[c * n + i] = gc[c * n + i];
            pos[c] = xc[c * n + i] + alpha * d;
            gd += static_cast<acc_t>(gc[c * n + i]) * static_cast<acc_t>(d);
        }
        ImageInt* row = nullptr;
        if (image != nullptr)
        {
            row = image + 3 * i;
#pragma unroll
            for (int c = 0; c < 3; ++c)
                image_prev[3 * i + c] = row[c];
        }
        wrap_store(x, y, z, xcorr, ycorr, zcorr, row, i, pos, box);
    }
    if (line_search)
        block_sum_into(gd, &ls[1]);
}

/// Pair and bonded terms are force_t values, so its epsilon is the relative
/// roundoff of both the forces and the energy.
constexpr double kForceRoundoff = std::numeric_limits<force_t>::epsilon();

/// Line-search verdicts, written by the device into the mapped host word.
constexpr int kSearching = 0;       ///< Rejected: the next trial is in place.
constexpr int kAccepted = 1;        ///< Armijo holds at the current trial.
constexpr int kNoDescent = 2;       ///< g·d ≥ 0: back at the origin, no search.
constexpr int kNonfiniteOrigin = 3; ///< Origin energy or slope is not finite.
constexpr int kNonfiniteEnergy = 4; ///< A trial energy is not finite.
constexpr int kExhausted = 5;       ///< Trial budget or α floor reached.
constexpr int kFault = 6;           ///< A trial evaluation raised a force fault.

/// Device state of one line search (the α of the trial is `ls[0]`).
struct alignas(16) LineState
{
    SystemScalars origin;
    int verdict;
    int attempt;
    int move;     ///< 1: `line_move` re-takes the trial at `target`.
    acc_t target; ///< α of that trial from x_prev (0 = the origin).
};

// Keep force words exactly, including the low FP64 ticks. Position and
// image rollback uses the direction phase's existing planar snapshots.
template <bool Restore>
__global__ void trial_snapshot(Frame::Atoms atoms, SystemScalars* scalars, LineState* line,
                               const internal::State* batch, int n)
{
    if (batch->decision.result() != Verdict::Continue || batch->failure)
        return;
    if constexpr (Restore)
    {
        if (line->verdict < kNonfiniteOrigin)
            return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
    {
        if constexpr (Restore)
        {
            *scalars = line->origin;
        }
        else
        {
            line->origin = *scalars;
        }
    }
    if (i >= n)
        return;
    auto* origin = reinterpret_cast<fixed_t*>(line + 1);
    fixed_t* force[] = {atoms.fx, atoms.fy, atoms.fz};
    for (int c = 0; c < 3; ++c)
    {
        if constexpr (Restore)
        {
            force[c][i] = origin[c * n + i];
        }
        else
        {
            origin[c * n + i] = force[c][i];
        }
    }
}

/// @brief Open the search at the tail of the direction phase: classify the
///        origin (finite energy and slope, g·d < 0). A search that cannot
///        start is sent back to the origin by the following `line_move`.
__global__ void line_begin(const acc_t* __restrict__ ls, LineState* state, volatile int* verdict, const int* enabled,
                           Ring ring, const acc_t* dir_max, const internal::State* batch, bool at_start)
{
    if (enabled && !*enabled)
        return;
    const acc_t gd = ls[1];
    const acc_t e0 = ls[2];
    int v = kSearching;
    if (!isfinite(e0) || !isfinite(gd))
    {
        v = kNonfiniteOrigin;
    }
    else if (!(gd < static_cast<acc_t>(0)))
    {
        v = kNoDescent;
    }
    else
    {
        // Only the first two unchanged measurements may supply the
        // criterion's missing energy difference. Read live graph state.
        if (batch)
            at_start = batch->completed == 0 || (batch->completed == 1 && batch->metrics.max_displacement == 0);
        if (at_start && ring.stored() == 0 && *dir_max <= 128 * kForceRoundoff && -gd <= 4 * kForceRoundoff * fabs(e0))
            v = kNoDescent;
    }
    state->verdict = v;
    state->attempt = 0;
    state->move = static_cast<int>(v != kSearching);
    state->target = static_cast<acc_t>(0);
#ifndef ATV_GPU_HIP
    if (verdict)
        *verdict = v;
#endif
}

/// @brief Armijo acceptance of the evaluated trial on the device: accept
///        `E − E0 <= c1 α g·d`, or contract α (to the floor) and schedule the
///        next trial, or stop at the budget / floor, a nonfinite energy or a
///        force fault. Publishes the verdict to the mapped host word.
__global__ void line_judge(const acc_t* __restrict__ energy, const ForceFault* __restrict__ fault, acc_t* ls,
                           LineState* state, acc_t c1, acc_t contract, acc_t min_alpha, int max_ls,
                           volatile int* verdict, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    if (state->verdict != kSearching)
    {
        // line_begin decided; its move to the origin already ran.
        state->move = 0;
#ifndef ATV_GPU_HIP
        if (verdict)
            *verdict = state->verdict;
#endif
        return;
    }
    const acc_t e = *energy;
    int v = kSearching;
    if (fault != nullptr && fault->kinds != 0)
    {
        v = kFault;
    }
    else if (!isfinite(e))
    {
        v = kNonfiniteEnergy;
    }
    else if (e - ls[2] <= c1 * ls[0] * ls[1])
    {
        v = kAccepted;
    }
    else if (ls[0] <= min_alpha || state->attempt + 1 == max_ls)
    {
        v = kExhausted;
    }
    state->move = 0;
    if (v == kSearching)
    {
        ls[0] = fmax(min_alpha, ls[0] * contract);
        ++state->attempt;
        state->move = 1;
        state->target = ls[0];
    }
    else if (enabled && v >= kNonfiniteOrigin)
    {
        state->move = 1;
        state->target = 0;
    }
    state->verdict = v;
#ifndef ATV_GPU_HIP
    if (verdict)
        *verdict = v;
#endif
}

// Temporarily disable every force kernel once the search has closed.
// A completed outer iteration stays disabled even if its last trial succeeded.
__global__ void gate_trial(internal::State* batch, const LineState* state, bool finish)
{
    if (batch->failure || batch->decision.result() != Verdict::Continue)
        return;
    if (finish && state->verdict >= kNonfiniteOrigin)
        batch->failure = state->verdict;
    batch->enabled = static_cast<int>(finish ? !batch->failure : state->verdict == kSearching);
}

/// Reconstruct the trial from the saved coordinates and image flags.
/// A null state restores the origin unconditionally on the host error path.
__global__ void line_move(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z, pos_t* __restrict__ xc,
                          pos_t* __restrict__ yc, pos_t* __restrict__ zc, ImageInt* __restrict__ image,
                          const ImageInt* __restrict__ image_prev, const mixed_t* __restrict__ x_prev,
                          const mixed_t* __restrict__ dir, const LineState* __restrict__ state, cuda::Box box,
                          const int* __restrict__ fixed, int n, const int* enabled)
{
    if ((enabled && !*enabled) || (state && !state->move))
        return;
    box = box.current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (fixed && fixed[i]))
        return;
    const mixed_t alpha = state ? static_cast<mixed_t>(state->target) : static_cast<mixed_t>(0);
    mixed_t pos[3];
#pragma unroll
    for (int c = 0; c < 3; ++c)
        pos[c] = alpha == 0 ? x_prev[c * n + i] : x_prev[c * n + i] + alpha * dir[c * n + i];
    ImageInt* row = nullptr;
    if (image != nullptr)
    {
        row = image + 3 * i;
#pragma unroll
        for (int c = 0; c < 3; ++c)
            row[c] = image_prev[3 * i + c];
    }
    wrap_store(x, y, z, xc, yc, zc, row, i, pos, box);
}

#ifdef ATV_GPU_HIP
constexpr int kVerdictPending = -1;

__global__ void publish_line_verdict(const LineState* state, int* verdict)
{
    __hip_atomic_store(verdict, state->verdict, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
#endif

/// Enqueue directly on the legacy default stream or inside an enclosing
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

void internal::throw_line_failure(int failure, const Frame& frame)
{
    switch (failure)
    {
    case kFault:
        cuda::throw_if_force_fault(frame);
        throw std::logic_error("CUDA LBFGS line search: fault verdict without a "
                               "device fault");
    case kNonfiniteOrigin:
        throw std::runtime_error("CUDA LBFGS nonfinite line-search origin");
    case kNonfiniteEnergy:
        throw std::runtime_error("CUDA LBFGS nonfinite trial energy");
    default:
        throw std::runtime_error("CUDA LBFGS line search exhausted its trial budget or "
                                 "alpha floor; at a minimum, use convergence tolerances "
                                 "above the rounding of the forces in this precision build");
    }
}

void LBFGS::build(const BuildContext& ctx)
{
    if (memory_ <= 0 || max_ls_ <= 0 || !std::isfinite(alpha0_) || alpha0_ <= 0 ||
        (ls_enabled_ &&
         (!std::isfinite(ls_c1_) || ls_c1_ <= 0 || ls_c1_ >= 1 || !std::isfinite(ls_contract_) || ls_contract_ <= 0 ||
          ls_contract_ >= 1 || !std::isfinite(ls_min_alpha_) || ls_min_alpha_ <= 0)))
    {
        throw std::invalid_argument("CUDA LBFGS requires finite positive "
                                    "controls and Armijo c1/contract in (0,1)");
    }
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
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_image_prev_, static_cast<size_t>(n3_) * sizeof(ImageInt)));
    ATV_CUDA_CHECK(cudaMemset(d_image_prev_, 0, static_cast<size_t>(n3_) * sizeof(ImageInt)));
    n_dots_ = kFirstPass + 2 * memory_;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_dot_, n_dots_ * sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_ring_state_, (3 + memory_) * sizeof(int)));
    ATV_CUDA_CHECK(cudaMemset(d_ring_state_, 0, (3 + memory_) * sizeof(int)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_rho_, 2 * (memory_ + 1) * sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMemset(d_rho_, 0, 2 * (memory_ + 1) * sizeof(acc_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_ls_, 3 * sizeof(acc_t)));
    ATV_CUDA_CHECK(cudaMemset(d_xprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_gprev_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_dir_, 0, bytes3n));
    ATV_CUDA_CHECK(cudaMemset(d_ls_, 0, 3 * sizeof(acc_t)));
    ATV_CUDA_CHECK(device_malloc(&d_line_state_, sizeof(LineState) + (ls_enabled_ ? sizeof(fixed_t) * n3_ : 0)));
    ATV_CUDA_CHECK(cudaMemset(d_line_state_, 0, sizeof(LineState)));
    ATV_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_verdict_), sizeof(int),
                                 cudaHostAllocMapped
#ifdef ATV_GPU_HIP
                                     | hipHostMallocCoherent
#endif
                                 ));
    *h_verdict_ = kSearching;
    ATV_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_verdict_), h_verdict_, 0));
    for (auto& g : graphs_)
        g.reset();
    trial_graph_.reset();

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
        conv_.measure(ctx, d_xprev_, step_, trace_);
        return;
    }
    if (ctx.at(ATV::minimizer::Phase::line_search))
    {
        if (!ls_enabled_)
            return;
        if (!ctx.runtime.opt.reeval_forces)
            throw std::logic_error("CUDA LBFGS line search requires Minimize force replay");
        const ATV::detail::ScopeExit restore(
            [&exec = ctx.runtime.exec, saved = ctx.runtime.exec.trial_evaluation] { exec.trial_evaluation = saved; });
        ctx.runtime.exec.trial_evaluation = true;
        auto& frame = ctx.frame;
        auto& a = frame.atoms;
        auto* state = static_cast<LineState*>(d_line_state_);
        auto* batch = ctx.runtime.opt.batch;
        // The direction phase opened the search. Only synchronous host
        // policies and unguarded evaluators use the mapped verdict.
        auto judge = [&] {
            line_judge<<<1, 1, 0, stream>>>(&frame.scalars->energy, frame.force_fault, d_ls_, state,
                                            static_cast<acc_t>(ls_c1_), static_cast<acc_t>(ls_contract_),
                                            static_cast<acc_t>(ls_min_alpha_), max_ls_, batch ? nullptr : d_verdict_,
                                            ctx.runtime.opt.enabled);
            line_move<<<cuda::grid_size(n_), cuda::kDefaultBlock, 0, stream>>>(
                a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.image, d_image_prev_, d_xprev_, d_dir_, state,
                ctx.runtime.host_box, ctx.runtime.opt.fixed, n_, ctx.runtime.opt.enabled);
        };
        if (batch)
        {
            trial_snapshot<false>
                <<<grid_size(n_), kDefaultBlock, 0, stream>>>(a, frame.scalars, state, batch->device, n_);
            for (int trial = 0; trial < max_ls_; ++trial)
            {
                gate_trial<<<1, 1, 0, stream>>>(batch->device, state, false);
                ctx.runtime.opt.reeval_forces();
                judge();
            }
            trial_snapshot<true>
                <<<grid_size(n_), kDefaultBlock, 0, stream>>>(a, frame.scalars, state, batch->device, n_);
            gate_trial<<<1, 1, 0, stream>>>(batch->device, state, true);
            return;
        }
        try
        {
            // line_judge stops the search by the budget at the latest.
            for (int trial = 0; trial < max_ls_; ++trial)
            {
                ctx.runtime.opt.reeval_forces();
#ifdef ATV_GPU_HIP
                auto verdict = std::atomic_ref(*h_verdict_);
                verdict.store(kVerdictPending, std::memory_order_relaxed);
                judge();
                publish_line_verdict<<<1, 1, 0, stream>>>(state, d_verdict_);
                ATV_CUDA_CHECK(cudaGetLastError());
                int result = verdict.load(std::memory_order_acquire);
                while (result == kVerdictPending)
                {
                    const auto status = hipStreamQuery(stream);
                    if (status != hipErrorNotReady)
                    {
                        ATV_CUDA_CHECK(status);
                    }
                    else if (hipPeekAtLastError() == hipErrorNotReady)
                    {
                        (void)hipGetLastError();
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                    result = verdict.load(std::memory_order_acquire);
                }
                switch (result)
                {
#else
                replay(trial_graph_, stream, judge);
                ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
                switch (*h_verdict_)
                {
#endif
                case kSearching:
                    continue;
                case kAccepted:
                case kNoDescent:
                    // The normal force phase evaluates this accepted point
                    // (the origin after a non-descent direction).
                    return;
                default:
                    internal::throw_line_failure(*h_verdict_, frame);
                }
            }
            throw std::logic_error("CUDA LBFGS line search: no verdict within "
                                   "the trial budget");
        }
        catch (...)
        {
            // No failed candidate is returned. The outer driver discards device
            // results and the evaluation-history transaction on this exception.
            line_move<<<cuda::grid_size(n_), cuda::kDefaultBlock, 0, stream>>>(
                a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.image, d_image_prev_, d_xprev_, d_dir_, nullptr,
                ctx.runtime.host_box, ctx.runtime.opt.fixed, n_, nullptr);
            cudaStreamSynchronize(stream);
            throw;
        }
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
                                            d_dot_, n_dots_, d_ls_, &frame.scalars->energy, ctx.runtime.opt.fixed, n,
                                            ctx.runtime.opt.enabled);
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
        apply_step<<<grid, block, 0, stream>>>(a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, d_x_, d_g_, d_q_, d_dir_,
                                               d_xprev_, d_gprev_, a.image, d_image_prev_, d_dot_ + kDirMax,
                                               static_cast<mixed_t>(alpha0_), d_ls_, ls_enabled_, frame.force_fault,
                                               a.tag, ctx.runtime.device_step, static_cast<long long>(ctx.step),
                                               ctx.runtime.host_box, ctx.runtime.opt.fixed, n, ctx.runtime.opt.enabled);
        if (ls_enabled_)
        {
            auto* state = static_cast<LineState*>(d_line_state_);
            auto* batch = ctx.runtime.opt.batch;
            // A batch delivers trace records asynchronously. Never read
            // that vector here while its callback may be appending to it.
            const bool host_start =
                !batch && ((step_ == 0 && trace_.empty()) ||
                           (step_ == 1 && trace_.size() == 1 && trace_.front().max_displacement == 0));
            line_begin<<<1, 1, 0, stream>>>(d_ls_, state, batch ? nullptr : d_verdict_, ctx.runtime.opt.enabled, ring,
                                            d_dot_ + kDirMax, batch ? batch->device : nullptr, host_start);
            line_move<<<grid, block, 0, stream>>>(a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.image, d_image_prev_,
                                                  d_xprev_, d_dir_, state, ctx.runtime.host_box, ctx.runtime.opt.fixed,
                                                  n, ctx.runtime.opt.enabled);
        }
    };
    // The legacy default stream cannot be captured (component tests drive
    // the optimizer on it); an enclosing capture records the kernels itself.
    // Keep the first two host trace decisions out of the reused graph.
    if (ctx.runtime.opt.batch || (ls_enabled_ && step_ < 2))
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
    trial_graph_.reset();
    cudaFree(d_x_);
    cudaFree(d_g_);
    cudaFree(d_xprev_);
    cudaFree(d_gprev_);
    cudaFree(d_q_);
    cudaFree(d_dir_);
    cudaFree(d_s_);
    cudaFree(d_y_);
    cudaFree(d_alpha_);
    cudaFree(d_image_prev_);
    d_image_prev_ = nullptr;
    cudaFree(d_dot_);
    cudaFree(d_ring_state_);
    cudaFree(d_rho_);
    cudaFree(d_ls_);
    cudaFree(d_line_state_);
    cudaFreeHost(h_verdict_);
    d_x_ = d_g_ = d_xprev_ = d_gprev_ = d_q_ = d_dir_ = nullptr;
    d_s_ = d_y_ = d_alpha_ = nullptr;
    d_dot_ = d_rho_ = d_ls_ = nullptr;
    d_ring_state_ = nullptr;
    d_line_state_ = nullptr;
    h_verdict_ = d_verdict_ = nullptr;
    conv_.destroy();
}

} // namespace ATV::cuda::minimizer
