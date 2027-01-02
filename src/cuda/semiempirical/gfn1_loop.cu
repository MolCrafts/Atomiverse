/// @file cuda/semiempirical/gfn1_loop.cu
/// @brief Capture and mix the device-resident GFN1 shell SCC loop.
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include "gfn1_workspace.cuh"
#include <functional>

namespace ATV::cuda::semiempirical
{
using gfn1::gfn1_max_history;
using gfn1::State;
using gfn1::System;
namespace
{
// Accumulate the new Gram row while the shell residual is in registers.
// Each block contributes one partial per live history entry.
constexpr int shell_threads = 64;
__global__ void residual(System s, double beta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = 2 * s.atoms;
    auto& st = *s.state;
    const int depth = s.depth;
    const int row = st.iterations % depth;
    using Products = ::cuda::std::array<double, gfn1_max_history>;
    Products products{};
    if (i < m)
    {
        double d = s.out[i] - s.q[i];
        if (!isfinite(d))
        {
            atomicCAS(&st.error, 0, -3);
        }
        else
        {
            atomic_max_nonneg(&st.metrics.residual, fabs(d));
        }
        atomicAdd(&st.trace, s.out[i] + s.neutral[i]);
        // Each atom has two consecutive shells. Precondition only their
        // neutral contrast, after recording the raw convergence metrics.
        const int partner = i ^ 1;
        const double other = s.out[partner] - s.q[partner];
        d += (1 - beta) * (d - 0.5 * (d + other));
        int slot = row * m + i;
        s.diff[slot] = d;
        s.history[slot] = s.q[i] + beta * d;
        for (int j = 0; j < depth && j <= st.iterations; ++j)
            products[j] = d * s.diff[j * m + i];
    }
    using Sum = cub::BlockReduce<Products, shell_threads>;
    __shared__ Sum::TempStorage tmp;
    const auto dots = Sum(tmp).Reduce(products, SumComponents<double, gfn1_max_history>{});
    if (!threadIdx.x)
    {
        for (int j = 0; j < depth && j <= st.iterations; ++j)
            atomicAdd(&st.gram[row][j], dots[j]);
    }
}
// Bounded bordered system. Match ChargeMixer's pivot floor and
// discard only the oldest residual on a rank-deficient history.
__device__ bool coefficients(State& st, int depth)
{
    int m = st.count;
    double a[gfn1_max_history + 1][gfn1_max_history + 2] = {};
    double scale = 0;
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            a[i][j] = st.gram[(st.first + i) % depth][(st.first + j) % depth];
            scale = fmax(scale, fabs(a[i][j]));
        }
        a[m][i] = a[i][m] = -1;
    }
    // Normalize only the local Gram copy. The ring stores raw dot products.
    if (!(scale > 0) || !isfinite(scale))
        return false;
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
            a[i][j] /= scale;
    }
    a[m][m + 1] = -1;
    for (int c = 0; c <= m; ++c)
    {
        int p = c;
        for (int r = c + 1; r <= m; ++r)
        {
            if (fabs(a[r][c]) > fabs(a[p][c]))
                p = r;
        }
        if (fabs(a[p][c]) < 1e-14)
            return false;
        for (int j = c; j <= m + 1; ++j)
        {
            double tmp = a[p][j];
            a[p][j] = a[c][j];
            a[c][j] = tmp;
        }
        for (int r = c + 1; r <= m; ++r)
        {
            double f = a[r][c] / a[c][c];
            for (int j = c + 1; j <= m + 1; ++j)
                a[r][j] -= f * a[c][j];
        }
    }
    for (int i = m; i >= 0; --i)
    {
        double x = a[i][m + 1];
        for (int j = i + 1; j <= m; ++j)
            x -= a[i][j] * st.coef[j];
        st.coef[i] = x / a[i][i];
        if (!isfinite(st.coef[i]))
            return false;
    }
    return true;
}
} // namespace
namespace internal
{
namespace
{
__global__ void vote_residual(ResidualThreshold threshold, const ConvergenceMetrics* metrics, const int* active,
                              Verdict* vote)
{
    if (!active || *active)
        *vote = threshold(metrics->residual);
}
} // namespace

Verdict SccResidual::verdict(const LoopState& state)
{
    const auto vote = threshold_(state.metrics.residual);
    if (vote == Verdict::Stop)
        throw std::runtime_error("SCC: invalid or unpublished charge residual");
    return vote;
}

Criterion::DevicePolicy SccResidual::device_policy() const
{
    return [threshold = threshold_](const ConvergenceMetrics* metrics, BigInt, const int* active, Verdict* vote,
                                    void* stream) {
        vote_residual<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(threshold, metrics, active, vote);
    };
}
} // namespace internal
namespace
{
__global__ void finish_iteration(State* state, int budget, bool required, cudaGraphConditionalHandle again)
{
    auto& st = *state;
    ++st.iterations;
    if (!isfinite(st.entropy))
        atomicCAS(&st.error, 0, -3);
    st.more = internal::SccResidual::finish(st.vote, required, st.iterations, budget, st.error);
    cudaGraphSetConditional(again, static_cast<unsigned int>(st.more));
}
__global__ void prepare_mix(State* state, int depth)
{
    auto& st = *state;
    if (!st.more)
        return;
    const int row = (st.iterations - 1) % depth;
    for (int j = 0; j < depth; ++j)
        st.gram[j][row] = st.gram[row][j];
    if (st.count == depth)
    {
        st.first = (st.first + 1) % depth;
    }
    else
    {
        ++st.count;
    }
    while (st.count > 1 && !coefficients(st, depth))
    {
        --st.count;
        st.first = (st.first + 1) % depth;
    }
    if (st.count == 1)
        st.coef[0] = 1;
    // The next row is overwritten only after the current solve has used it.
    for (double& dot : st.gram[st.iterations % depth])
        dot = 0;
    st.metrics.residual = st.trace = 0;
}
__global__ void mix(System s)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = 2 * s.atoms;
    const auto& st = *s.state;
    if (i >= m || !st.more)
        return;
    double q = 0;
    for (int j = 0; j < st.count; ++j)
        q += st.coef[j] * s.history[((st.first + j) % s.depth) * m + i];
    s.q[i] = q;
}

class SccStage final : public cuda::Component
{
    const char* name_;
    std::function<void()> submit_;

  public:
    SccStage(const char* name, std::function<void()> submit) : name_(name), submit_(std::move(submit)) {}
    [[nodiscard]] std::string name() const override { return name_; }
    void launch(const LaunchContext& /*ctx*/) override { submit_(); }
};
} // namespace

void gfn1::SccDriver::check(State* state, cudaStream_t stream)
{
    auto* criterion = criteria_.front();
    criterion->device_policy()(&state->metrics, 0, nullptr, &state->vote, stream);
    finish_iteration<<<1, 1, 0, stream>>>(state, budget, criterion->contributes_to_convergence(), again);
}

void gfn1::SccDriver::capture(const BuildContext& ctx, int max_scc)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    budget = max_scc;
    build_borrowed_(ctx.runtime, ctx.frame);
    try
    {
        // WHILE dispatches exactly one more step per positive device verdict.
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));

        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&again, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        params.conditional.handle = again;
        cudaGraphNode_t node = nullptr;
        ATV_CUDA_CHECK(cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params));
        auto* body = params.conditional.phGraph_out[0];
        ATV_CUDA_CHECK(
            cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t result{};
        try
        {
            step_borrowed_(ctx.runtime, ctx.frame, 0);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        catch (...)
        {
            cudaStreamEndCapture(stream, &result);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &result));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }
    catch (...)
    {
        destroy_borrowed_(ctx.runtime, ctx.frame);
        throw;
    }
}

gfn1::SccDriver::~SccDriver()
{
    if (exec)
        cudaGraphExecDestroy(exec);
    if (graph)
        cudaGraphDestroy(graph);
}

void GFN1::Workspace::capture(const BuildContext& ctx, const GFN1& method)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    using ATV::scc::Phase;
    loop.on(Phase::shift).add(SccStage{"scc_shift", [this, stream] {
                                           scc->hamiltonian(s.q, s.g.gamma, s.cubic, s.ao_shell, s.g.overlap, s.g.h0,
                                                            s.v, h, stream);
                                       }});
    loop.on(Phase::diagonalize).add(SccStage{"scc_diagonalize", [this, stream] { diagonalize(stream); }});
    loop.on(Phase::charges)
        .add(SccStage{"scc_charges", [this, stream, beta = method.mix_beta()] {
                          populations().excess(2 * s.atoms, s.offset, s.neutral, p, s.g.overlap, s.out, stream);
                          residual<<<grid_size(2 * s.atoms, shell_threads), shell_threads, 0, stream>>>(s, beta);
                      }});
    loop.on(Phase::mix).add(SccStage{"scc_mix", [this, stream] {
                                         loop.check(s.state, stream);
                                         prepare_mix<<<1, 1, 0, stream>>>(s.state, s.depth);
                                         mix<<<grid_size(2 * s.atoms), kDefaultBlock, 0, stream>>>(s);
                                     }});
    loop.add_criterion(internal::SccResidual{method.tol()});
    loop.capture(ctx, method.max_iter());
}
} // namespace ATV::cuda::semiempirical
