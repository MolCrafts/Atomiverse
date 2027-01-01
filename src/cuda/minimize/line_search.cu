/// @file cuda/minimize/line_search.cu
/// @brief Kernels and the device loop of the line search of CG and L-BFGS.

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/internal/line_search.cuh"
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::minimizer::internal
{
namespace
{

/// Pair and bonded terms are force_t values, so its epsilon is the relative
/// roundoff of both the forces and the energy.
constexpr double kRoundoff = std::numeric_limits<force_t>::epsilon();

enum class Outcome : int
{
    kSearching = 0,
    kAccepted,        ///< The atoms stand at the accepted step.
    kStationary,      ///< Nothing to descend along. The atoms stand at the origin.
    kExhausted,       ///< No lower energy. The atoms are back at the origin.
    kNonfiniteOrigin, ///< The origin energy or slope is not finite.
    kFault,           ///< A force evaluation raised a fault.
};

/// One search along one direction, energies relative to the origin.
struct Bracket
{
    double slope0;    ///< Slope at the origin, negative.
    double alpha;     ///< Next trial, or the selected step once closed.
    double alpha_max; ///< Displacement cap.
    double low;       ///< Best step so far.
    double f_low;     ///< Its energy.
    double high;      ///< Other end of the bracket.
    int trials;
    bool zoom;       ///< The bracket is closed and bisected.
    bool closed;     ///< No further trial.
    bool sufficient; ///< `alpha` was evaluated and lowers the energy enough.
};

struct SearchState
{
    // Reduced in parallel by `measure_direction`.
    double slope, direction_max, norm2, gradient_max;
    int turned; ///< The direction differs from steepest descent.

    double trial_slope; ///< Reduced in parallel at every trial.
    double energy;      ///< Origin energy.
    double evaluated;   ///< Step whose forces the Frame holds.
    double target;      ///< Step of the next move.
    Bracket line;
    Outcome outcome;
    int starts;   ///< Searches begun since build, up to two.
    bool moved;   ///< An earlier search has left its origin.
    bool move;    ///< `move_atoms` has work.
    bool fresh;   ///< The image flags of the origin are not saved yet.
    bool descend; ///< The move also turns the direction to steepest descent.
};

__device__ Bracket open_line(const LineSearchRule& rule, double slope, double direction_max)
{
    Bracket b{};
    b.slope0 = slope;
    const double cap = direction_max > 1e-20 ? rule.max_step / direction_max : 1.0;
    b.alpha_max = fmax(cap, rule.min_alpha);
    b.alpha = fmin(1.0, b.alpha_max);
    // A bracket needs room to grow below the cap.
    if (rule.mode == LineSearchMode::StrongWolfe && !(b.alpha < b.alpha_max))
        b.alpha = 0.5 * b.alpha_max;
    b.closed = !(slope < 0);
    return b;
}

__device__ bool lowers_enough(const Bracket& b, const LineSearchRule& rule, double alpha, double f)
{
    return isfinite(f) && f <= rule.c1 * alpha * b.slope0;
}

__device__ void accept(Bracket& b)
{
    b.closed = true;
    b.sufficient = true;
}

/// Give up on the curvature condition and settle for the best step so far.
__device__ void settle(Bracket& b, const LineSearchRule& rule)
{
    b.closed = true;
    b.alpha = b.low;
    b.sufficient = b.low > 0 && lowers_enough(b, rule, b.low, b.f_low);
}

__device__ void judge_armijo(Bracket& b, const LineSearchRule& rule, double f)
{
    constexpr double contract = 0.5;
    if (lowers_enough(b, rule, b.alpha, f))
    {
        accept(b);
    }
    else if (b.alpha <= rule.min_alpha || b.trials >= rule.budget)
    {
        b.closed = true;
    }
    else
    {
        b.alpha = fmax(b.alpha * contract, rule.min_alpha);
    }
}

__device__ void judge_wolfe(Bracket& b, const LineSearchRule& rule, double f, double slope)
{
    const bool rejected = !lowers_enough(b, rule, b.alpha, f) || ((b.zoom || b.low > 0) && f >= b.f_low);
    if (!rejected && fabs(slope) <= -rule.c2 * b.slope0)
    {
        accept(b);
        return;
    }
    if (rejected)
    {
        b.high = b.alpha;
        b.zoom = true;
    }
    else if (b.zoom || slope >= 0)
    {
        if (!b.zoom || slope * (b.high - b.low) >= 0)
            b.high = b.low;
        b.low = b.alpha;
        b.f_low = f;
        b.zoom = true;
    }
    else
    {
        // Still descending: grow toward the cap.
        b.low = b.alpha;
        b.f_low = f;
        if (b.alpha >= b.alpha_max || b.trials >= rule.budget)
        {
            settle(b, rule);
            return;
        }
        b.alpha = fmin(2.0 * b.alpha, b.alpha_max);
        return;
    }
    if (b.trials >= rule.budget || fabs(b.high - b.low) < 1e-14)
    {
        settle(b, rule);
        return;
    }
    b.alpha = 0.5 * (b.low + b.high);
}

/// @brief Slope, largest component and distance from steepest descent of the
///        direction, with the same numbers of the gradient for a restart.
__global__ void measure_direction(const mixed_t* __restrict__ g, const mixed_t* __restrict__ d, SearchState* state,
                                  int n3, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<acc_t, 2> sums{};
    acc_t dj = 0;
    acc_t gj = 0;
    if (j < n3)
    {
        dj = d[j];
        gj = g[j];
        sums = {gj * dj, gj * gj};
    }
    using Sum = cub::BlockReduce<::cuda::std::array<acc_t, 2>, kDefaultBlock>;
    using Max = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ union {
        Sum::TempStorage sum;
        Max::TempStorage max;
    } scratch;
    const auto sum = Sum(scratch.sum).Reduce(sums, SumComponents<acc_t, 2>{});
    __syncthreads();
    const acc_t direction_max = Max(scratch.max).Reduce(fabs(dj), ::cuda::maximum<>{});
    __syncthreads();
    const acc_t gradient_max = Max(scratch.max).Reduce(fabs(gj), ::cuda::maximum<>{});
    const bool turned = __syncthreads_or(static_cast<int>(dj != -gj)) != 0;
    if (threadIdx.x == 0)
    {
        atomicAdd(&state->slope, sum[0]);
        atomicAdd(&state->norm2, sum[1]);
        atomic_max_nonneg(&state->direction_max, direction_max);
        atomic_max_nonneg(&state->gradient_max, gradient_max);
        if (turned)
            state->turned = 1;
    }
}

__device__ void aim(SearchState& s, double target)
{
    s.move = true;
    s.target = target;
}

/// Search along steepest descent, which `move_atoms` writes with the trial.
__device__ void descend(SearchState& s, const LineSearchRule& rule)
{
    s.turned = 0;
    s.descend = true;
    s.line = open_line(rule, -s.norm2, s.gradient_max);
}

__global__ void begin_search(SearchState* state, LineSearchRule rule, const double* energy, const ForceFault* fault,
                             bool hold, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    auto& s = *state;
    s.energy = *energy;
    s.evaluated = 0;
    s.trial_slope = 0;
    s.move = false;
    s.fresh = true;
    s.descend = false;
    const bool at_start = hold && s.starts < 2 && !s.moved;
    s.starts = min(s.starts + 1, 2);
    if (fault && fault->kinds)
    {
        s.outcome = Outcome::kFault;
        return;
    }
    if (!isfinite(s.energy) || !isfinite(s.slope) || !isfinite(s.norm2))
    {
        s.outcome = Outcome::kNonfiniteOrigin;
        return;
    }
    if (s.slope < 0)
    {
        s.line = open_line(rule, s.slope, s.direction_max);
    }
    else
    {
        descend(s, rule);
    }
    // Bound both the largest force and the predicted drop, so a large energy
    // offset cannot hide a real force.
    const bool roundoff =
        s.turned == 0 && s.gradient_max <= 128 * kRoundoff && s.norm2 <= 4 * kRoundoff * fabs(s.energy);
    if (s.line.closed || (at_start && roundoff))
    {
        s.outcome = Outcome::kStationary;
        return;
    }
    s.outcome = Outcome::kSearching;
    aim(s, s.line.alpha);
}

/// @brief Slope of the energy along the direction at the trial.
__global__ void trial_slope(const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy,
                            const fixed_t* __restrict__ fz, const mixed_t* __restrict__ d, SearchState* state,
                            const int* __restrict__ fixed, int n, const int* enabled)
{
    if ((enabled && !*enabled) || state->outcome != Outcome::kSearching)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t mine = 0;
    if (i < n && (!fixed || !fixed[i]))
    {
        mine = -(decode_force<acc_t>(fx[i]) * d[i] + decode_force<acc_t>(fy[i]) * d[n + i] +
                 decode_force<acc_t>(fz[i]) * d[2 * n + i]);
    }
    using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ Reduce::TempStorage scratch;
    const acc_t sum = Reduce(scratch).Sum(mine);
    if (threadIdx.x == 0)
        atomicAdd(&state->trial_slope, sum);
}

/// Continue the enclosing WHILE node. Handle 0 is a launch outside a graph.
__device__ void set_loop([[maybe_unused]] unsigned long long loop, [[maybe_unused]] bool on)
{
#ifndef ATV_GPU_HIP
    if (loop)
        cudaGraphSetConditional(loop, on ? 1u : 0u);
#endif
}

__global__ void enter_loop(const SearchState* state, unsigned long long loop, const int* enabled)
{
    set_loop(loop, (enabled == nullptr || *enabled != 0) && state->outcome == Outcome::kSearching);
}

/// @brief Judge the trial and choose the next move.
__global__ void judge_trial(SearchState* state, LineSearchRule rule, const double* energy, const ForceFault* fault,
                            int* history, unsigned long long loop, const int* enabled)
{
    auto& s = *state;
    if ((enabled && !*enabled) || s.outcome != Outcome::kSearching)
    {
        s.move = false;
        return;
    }
    auto& b = s.line;
    s.move = false;
    s.descend = false;
    s.evaluated = b.alpha;
    const double slope = s.trial_slope;
    s.trial_slope = 0;
    if (fault && fault->kinds)
    {
        s.outcome = Outcome::kFault;
        aim(s, 0);
        set_loop(loop, false);
        return;
    }
    double f = *energy - s.energy;
    // When the expected drop is below the resolution of the energy, the two
    // end slopes integrate it (exact for a quadratic).
    const double noise = 4 * kRoundoff * fabs(s.energy);
    const double tie = kPrecisionMode == PrecisionMode::Double ? 0 : noise;
    if (fabs(f) <= tie && isfinite(slope) && fabs(b.alpha * b.slope0) <= noise)
        f = 0.5 * b.alpha * (b.slope0 + slope);

    ++b.trials;
    if (rule.mode == LineSearchMode::StrongWolfe)
    {
        judge_wolfe(b, rule, f, slope);
    }
    else
    {
        judge_armijo(b, rule, f);
    }
    if (b.closed && b.sufficient)
    {
        s.outcome = Outcome::kAccepted;
        s.moved = true;
        if (b.alpha != s.evaluated)
            aim(s, b.alpha);
    }
    else
    {
        if (b.closed && s.turned)
        {
            // The direction carries stale curvature or conjugacy.
            descend(s, rule);
            for (int k = 0; history && k < 3; ++k)
                history[k] = 0;
        }
        if (b.closed)
            s.outcome = Outcome::kExhausted;
        aim(s, b.closed ? 0 : b.alpha);
    }
    set_loop(loop, s.outcome == Outcome::kSearching);
}

/// @brief Place the atoms at `target` along the direction from the origin.
__global__ void move_atoms(Frame::Atoms a, ImageInt* __restrict__ image0, const mixed_t* __restrict__ origin,
                           const mixed_t* __restrict__ g, mixed_t* __restrict__ d, const SearchState* state,
                           cuda::Box box, const int* __restrict__ fixed, int n, const int* enabled)
{
    if ((enabled && !*enabled) || !state->move)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (fixed && fixed[i]))
        return;
    box = box.current();
    const auto alpha = static_cast<mixed_t>(state->target);
    mixed_t pos[3];
#pragma unroll
    for (int c = 0; c < 3; ++c)
    {
        const int k = c * n + i;
        if (state->descend)
            d[k] = -g[k];
        pos[c] = alpha == 0 ? origin[k] : origin[k] + alpha * d[k];
        if (a.image && state->fresh)
        {
            image0[3 * i + c] = a.image[3 * i + c];
        }
        else if (a.image)
        {
            a.image[3 * i + c] = image0[3 * i + c];
        }
    }
    box.wrap_position(pos[0], pos[1], pos[2], a.image ? a.image + 3 * i : nullptr);
    store_position(a.x, a.x_corr, i, pos[0]);
    store_position(a.y, a.y_corr, i, pos[1]);
    store_position(a.z, a.z_corr, i, pos[2]);
}

__global__ void end_move(SearchState* state, const int* enabled)
{
    if ((enabled && !*enabled) || !state->move)
        return;
    state->fresh = false;
}

/// Without a conditional node every trial of the budget is launched, and the
/// force kernels skip those after the end of the search.
__global__ void gate_trial(State* batch, const SearchState* state)
{
    if (!batch->failure && batch->decision.result() == Verdict::Continue)
        batch->enabled = static_cast<int>(state->outcome == Outcome::kSearching);
}

/// @brief Close the search of a bounded submission. The force phase that
///        follows is skipped when the Frame already holds its result.
__global__ void finish_search(State* batch, const SearchState* state)
{
    if (batch->failure || batch->decision.result() != Verdict::Continue)
        return;
    if (state->outcome >= Outcome::kNonfiniteOrigin)
        batch->failure = static_cast<int>(state->outcome);
    batch->search_exhausted = state->outcome == Outcome::kExhausted;
    batch->forces_current = state->outcome == Outcome::kStationary ||
                            (state->outcome == Outcome::kAccepted && state->line.alpha == state->evaluated);
    batch->enabled = static_cast<int>(batch->failure == 0 && !batch->forces_current);
}

__global__ void resume_batch(State* batch)
{
    if (batch->forces_current)
        batch->enabled = 1;
    batch->forces_current = false;
}

} // namespace

void throw_line_failure(int failure, const Frame& frame)
{
    if (static_cast<Outcome>(failure) == Outcome::kNonfiniteOrigin)
        throw std::runtime_error("CUDA line search: the energy or slope at the origin is not finite");
    cuda::throw_if_force_fault(frame);
    throw std::logic_error("CUDA line search: fault outcome without a device fault");
}

void LineSearch::build(int n, const LineSearchRule& rule, const Vectors& vectors, const char* failure)
{
    if (rule.budget <= 0)
        throw std::invalid_argument("CUDA line search: the trial budget must be positive");
    n_ = n;
    rule_ = rule;
    v_ = vectors;
    failure_ = failure;
    loop_.reset();
    ATV_CUDA_CHECK(device_malloc(&d_image_, 3 * static_cast<std::size_t>(n) * sizeof(ImageInt)));
    ATV_CUDA_CHECK(device_malloc(&d_state_, sizeof(SearchState)));
    ATV_CUDA_CHECK(cudaMemset(d_state_, 0, sizeof(SearchState)));
    ATV_CUDA_CHECK(cudaMallocHost(&h_outcome_, sizeof(int)));
    *h_outcome_ = static_cast<int>(Outcome::kStationary);
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
}

void LineSearch::destroy()
{
    loop_.reset();
    cudaFree(d_image_);
    cudaFree(d_state_);
    cudaFreeHost(h_outcome_);
    if (side_)
        cudaStreamDestroy(side_);
    d_image_ = nullptr;
    d_state_ = nullptr;
    h_outcome_ = nullptr;
    side_ = nullptr;
}

void LineSearch::move_(const LaunchContext& ctx, cudaStream_t stream)
{
    auto* state = static_cast<SearchState*>(d_state_);
    const auto& opt = ctx.runtime.opt;
    move_atoms<<<grid_size(n_), kDefaultBlock, 0, stream>>>(ctx.frame.atoms, d_image_, v_.origin, v_.gradient,
                                                            v_.direction, state, ctx.runtime.host_box, opt.fixed, n_,
                                                            opt.enabled);
    end_move<<<1, 1, 0, stream>>>(state, opt.enabled);
}

void LineSearch::begin(const LaunchContext& ctx, int* history, bool hold)
{
    history_ = history;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* state = static_cast<SearchState*>(d_state_);
    const int* enabled = ctx.runtime.opt.enabled;
    const int n3 = 3 * n_;
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, offsetof(SearchState, trial_slope), stream));
    measure_direction<<<grid_size(n3), kDefaultBlock, 0, stream>>>(v_.gradient, v_.direction, state, n3, enabled);
    begin_search<<<1, 1, 0, stream>>>(state, rule_, &ctx.frame.scalars->energy, ctx.frame.force_fault, hold, enabled);
    move_(ctx, stream);
}

void LineSearch::enqueue_trial_(const LaunchContext& ctx, cudaStream_t stream, unsigned long long loop)
{
    auto* state = static_cast<SearchState*>(d_state_);
    auto& opt = ctx.runtime.opt;
    {
        const ATV::detail::ScopeExit restore([&ctx, saved = ctx.runtime.stream] { ctx.runtime.stream = saved; });
        ctx.runtime.stream = stream;
        opt.reeval_forces();
    }
    const auto& a = ctx.frame.atoms;
    trial_slope<<<grid_size(n_), kDefaultBlock, 0, stream>>>(a.fx, a.fy, a.fz, v_.direction, state, opt.fixed, n_,
                                                             opt.enabled);
    judge_trial<<<1, 1, 0, stream>>>(state, rule_, &ctx.frame.scalars->energy, ctx.frame.force_fault, history_, loop,
                                     opt.enabled);
    move_(ctx, stream);
}

void LineSearch::run(const LaunchContext& ctx)
{
    auto& opt = ctx.runtime.opt;
    if (!opt.reeval_forces)
        throw std::logic_error("CUDA line search requires the force phase of Minimize");
    const ATV::detail::ScopeExit restore(
        [&exec = ctx.runtime.exec, saved = ctx.runtime.exec.trial_evaluation] { exec.trial_evaluation = saved; });
    ctx.runtime.exec.trial_evaluation = true;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* state = static_cast<SearchState*>(d_state_);
    auto* batch = opt.batch;
    // A restart along steepest descent has a budget of its own.
    const int budget = 2 * rule_.budget;
    bool in_graph = false;
#ifndef ATV_GPU_HIP
    const auto key = opt.trial_graph_key ? opt.trial_graph_key() : std::nullopt;
    if (key)
    {
        if (!loop_.ready() || loop_key_ != *key)
        {
            loop_.build([&](int) -> cudaGraph_t {
                cudaGraph_t graph = nullptr;
                ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                try
                {
                    graph_capture::splice_conditional(
                        stream, side_, cudaGraphCondTypeWhile,
                        [&](cudaGraphConditionalHandle handle) {
                            enter_loop<<<1, 1, 0, stream>>>(state, handle, opt.enabled);
                        },
                        [&](cudaStream_t body, cudaGraphConditionalHandle handle) {
                            enqueue_trial_(ctx, body, handle);
                        });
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
            loop_key_ = *key;
        }
        ATV_CUDA_CHECK(loop_.launch(stream));
        in_graph = true;
    }
#endif
    if (!in_graph && batch)
    {
        for (int trial = 0; trial < budget; ++trial)
        {
            gate_trial<<<1, 1, 0, stream>>>(batch->device, state);
            enqueue_trial_(ctx, stream, 0);
        }
    }
    else if (!in_graph)
    {
        // An evaluator that the host drives itself cannot join a graph.
        // Whether to call it again is the one word the host needs.
        for (int trial = 0; trial < budget; ++trial)
        {
            ATV_CUDA_CHECK(cudaMemcpyAsync(h_outcome_, &state->outcome, sizeof(int), cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (static_cast<Outcome>(*h_outcome_) != Outcome::kSearching)
                break;
            enqueue_trial_(ctx, stream, 0);
        }
    }
    if (batch)
    {
        batch->exhausted_reason = failure_.c_str();
        finish_search<<<1, 1, 0, stream>>>(batch->device, state);
    }
    else
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(h_outcome_, &state->outcome, sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void LineSearch::resume(const LaunchContext& ctx)
{
    if (auto* batch = ctx.runtime.opt.batch)
        resume_batch<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(batch->device);
}

void LineSearch::report(const LaunchContext& ctx)
{
    if (ctx.runtime.opt.batch)
        return;
    const auto outcome = static_cast<Outcome>(*h_outcome_);
    if (outcome >= Outcome::kNonfiniteOrigin)
        throw_line_failure(*h_outcome_, ctx.frame);
    if (auto* status = ctx.runtime.loop.status; status && outcome == Outcome::kExhausted)
    {
        status->stop_requested = true;
        status->reason = failure_;
    }
}

} // namespace ATV::cuda::minimizer::internal
