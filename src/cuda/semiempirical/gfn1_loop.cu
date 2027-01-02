/// @file cuda/semiempirical/gfn1_loop.cu
/// @brief Capture and mix the device-resident GFN1 shell SCC loop.
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include "gfn1_workspace.cuh"
#include "scc_coefficients.cuh"
#include <algorithm>
#include <functional>

namespace ATV::cuda::semiempirical
{
using gfn1::gfn1_max_history;
using gfn1::SpectrumStep;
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
    int m = s.shells;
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
        // Only GFN1 preconditions the neutral contrast within an atom.
        if (!s.g.ipea)
        {
            const auto layout = s.g.layout;
            const int a = layout.atom[i];
            const int first = layout.first[a];
            const int end = layout.first[a + 1];
            double sum = 0;
            for (int j = first; j < end; ++j)
                sum += s.out[j] - s.q[j];
            d += (1 - beta) * (d - sum / (end - first));
        }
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
} // namespace
namespace internal
{
namespace
{
__global__ void vote_residual(ResidualThreshold threshold, const ConvergenceMetrics* metrics, const int* active,
                              Verdict* vote)
{
    if (!active || *active)
        *vote = threshold(metrics->residual, metrics->energy_change);
}
} // namespace

Verdict SccResidual::verdict(const LoopState& state)
{
    const auto vote = threshold_(state.metrics.residual, state.metrics.energy_change);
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
__device__ void prepare_mix(State& st, int depth)
{
    if (st.count == depth)
    {
        st.first = (st.first + 1) % depth;
    }
    else
    {
        ++st.count;
    }
    while (st.count > 1 && !internal::coefficients<gfn1_max_history>(st, depth))
    {
        --st.count;
        st.first = (st.first + 1) % depth;
    }
    if (st.count == 1)
        st.coef[0] = 1;
    st.metrics.residual = st.trace = 0;
}
// Projectors seed the mixer but can never issue an SCC convergence vote.
// Leave at least half the iteration budget to the exact thermal solver.
__global__ void advance_prediction(State* state, int depth, int occupied, double target, int limit, bool refining,
                                   cudaGraphConditionalHandle again)
{
    auto& st = *state;
    const auto& estimate = st.projection;
    const bool valid =
        estimate.defect == 0 && fabs(estimate.trace[gfn1::Projection::steps] + estimate.trace_change - occupied) < 0.01;
    const bool repeat = valid && st.error == 0 && st.metrics.residual > target && st.iterations + 1 < limit;
    // Start the thermal solve at the last input charges, without carrying
    // over Anderson residuals computed with integer occupations.
    const bool use = valid && st.error == 0 && (!refining || repeat);
    if (!use)
    {
        // Reject an unresolved frontier without mixing its charges.
        const int slot = threadIdx.x;
        st.gram[slot / gfn1_max_history][slot % gfn1_max_history] = 0.;
    }
    __syncthreads();
    const int j = threadIdx.x;
    const int row = st.iterations % depth;
    if (use && j < depth)
        st.gram[j][row] = st.gram[row][j];
    __syncthreads();
    if (threadIdx.x)
        return;
    ++st.iterations;
    st.more = use;
    cudaGraphSetConditional(again, static_cast<unsigned int>(repeat));
    if (use)
    {
        prepare_mix(st, depth);
        for (double& dot : st.gram[st.iterations % depth])
            dot = 0;
    }
    else
    {
        st.metrics.residual = st.trace = 0.;
        st.count = 0;
        st.first = st.iterations % depth;
    }
}
// One lane per history column. Vote while completing the symmetric Gram
// row. The bounded bordered solve uses that row before clearing the next.
__global__ void finish_iteration(State* state, int depth, internal::ResidualThreshold threshold, int budget,
                                 bool required, int final_solves, cudaGraphConditionalHandle again)
{
    auto& st = *state;
    const int j = threadIdx.x;
    const int row = st.iterations % depth;
    if (j < depth)
        st.gram[j][row] = st.gram[row][j];
    __syncthreads();
    if (!j)
    {
        if (st.eigen_info)
            atomicCAS(&st.error, 0, st.eigen_info);
        if (!isfinite(st.entropy) || !isfinite(st.energy))
            atomicCAS(&st.error, 0, -3);
        st.metrics.energy_change = st.iterations ? fabs(st.energy - st.previous) * units::kHartreeInEv : HUGE_VAL;
        // An approximate mixing step cannot vote for convergence or
        // supply either energy of the stopping test.
        const bool trial = st.predictor || st.response.predicting();
        if (trial)
            st.metrics.energy_change = HUGE_VAL;
        // The trial rows approximate a different fixed-point map. Once a
        // full solve refreshes the orbitals, start its Pulay history here.
        // IPEA first needs two full solves to leave its projector.
        const bool respond = final_solves == 1 || st.thermal_steps == 2;
        if (!trial && respond && !isfinite(st.previous))
        {
            st.first = row;
            st.count = 0;
        }
        st.previous = trial ? HUGE_VAL : st.energy;
        st.previous_residual = st.metrics.residual >= threshold.tolerance ? st.metrics.residual : 0.;
        ++st.iterations;
        // GFN1 has no energy test that would hold back a trial.
        const double voted = trial ? fmax(st.metrics.residual, threshold.tolerance) : st.metrics.residual;
        st.more = internal::SccResidual::finish(threshold(voted, st.metrics.energy_change), required, st.iterations,
                                                budget, st.error);
        cudaGraphSetConditional(again, static_cast<unsigned int>(st.more));
        if (st.more)
        {
            // Never use a trial energy on either side of the convergence
            // test. Reserve the full solves even if the budget runs out.
            if (respond)
            {
                st.response.advance(st.metrics.residual, threshold.tolerance, budget - st.iterations, final_solves);
            }
            prepare_mix(st, depth);
        }
    }
    __syncthreads();
    if (st.more)
        st.gram[st.iterations % depth][j] = 0;
}
// A Newton direction assumes local linearity. Keep the Anderson history
// live so an uphill trial can return to damped mixing.
__global__ void newton_gate(State* state, double tolerance, cudaGraphConditionalHandle update)
{
    auto& st = *state;
    const double current = st.previous_residual;
    const bool later = st.iterations > 1;
    if (later && current >= st.newton_residual)
        st.reject_newton = true;
    // A lagged Jacobian leaves an error of order |r_old| |r_new| in
    // electron units. Try at most one such step before rebuilding.
    st.reuse_jacobian = later && !st.reuse_jacobian && st.newton_residual * current < tolerance;
    st.newton_residual = current;
    cudaGraphSetConditional(update, static_cast<unsigned>(st.more && !st.reject_newton && !st.reuse_jacobian));
}

__global__ void chord_rhs(System s, double* rhs, cudaGraphConditionalHandle reuse)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& st = *s.state;
    const bool active = st.more && !st.reject_newton && st.reuse_jacobian;
    if (!i)
        cudaGraphSetConditional(reuse, static_cast<unsigned>(active));
    if (active && i < s.shells)
        rhs[i] = s.out[i] - s.q[i];
}

__global__ void mix(System s, const double* step, const int* status)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = s.shells;
    const auto& st = *s.state;
    if (i >= m || !st.more)
        return;
    if (step && !st.reject_newton && !*status)
    {
        s.q[i] += step[i];
        return;
    }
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

void gfn1::SccDriver::check(State* state, int depth, int final_solves, cudaStream_t stream)
{
    if (step != SpectrumStep::diagonalize)
    {
        const bool coarse = step == SpectrumStep::coarse;
        // The reference polynomial is recorded just once.
        const int limit = step == SpectrumStep::reference ? 0 : (coarse ? gfn1_max_history : 2 * gfn1_max_history);
        const double target = coarse ? 1.e-5 : std::max(0.5 * tolerance, 1.e-11);
        advance_prediction<<<1, gfn1_max_history * gfn1_max_history, 0, stream>>>(state, depth, occupied, target, limit,
                                                                                  step == SpectrumStep::refine, again);
        return;
    }
    const auto& criterion = dynamic_cast<const internal::SccResidual&>(*criteria_.front());
    finish_iteration<<<1, gfn1_max_history, 0, stream>>>(state, depth, criterion.threshold(), budget,
                                                         criterion.contributes_to_convergence(), final_solves, again);
}
void gfn1::SccDriver::capture(const BuildContext& ctx, int max_scc, int pairs, double tol)
{
    occupied = pairs;
    tolerance = tol;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    budget = max_scc;
    build_borrowed_(ctx.runtime, ctx.frame);
    try
    {
        // WHILE dispatches exactly one more step per positive device verdict.
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));

        cudaGraphNode_t node = nullptr;
        auto append = [&](SpectrumStep mode) {
            step = mode;
            auto* previous = node;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&again, graph, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            params.conditional.handle = again;
            ATV_CUDA_CHECK(
                cudaGraphAddNode(&node, graph, previous ? &previous : nullptr, nullptr, previous ? 1 : 0, &params));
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
        };
        if (occupied)
        {
            append(SpectrumStep::coarse);
            append(SpectrumStep::reference);
            append(SpectrumStep::refine);
        }
        append(SpectrumStep::diagonalize);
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

void internal::Gfn1Workspace::capture(const BuildContext& ctx, const ATV::semiempirical::SccControls& method)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    using ATV::scc::Phase;
    loop.on(Phase::shift).add(SccStage{"scc_shift", [this, stream] {
                                           interactions().hamiltonian(s.q, s.g.gamma, s.cubic, s.ao_shell, s.g.overlap,
                                                                      s.g.h0, s.v, h, stream);
                                       }});
    loop.on(Phase::diagonalize).add(SccStage{"scc_diagonalize", [this, stream] { diagonalize(stream); }});
    const bool ipea = s.g.ipea;
    loop.on(Phase::charges).add(SccStage{"scc_charges", [this, stream, beta = method.mix_beta()] {
                                             residual<<<grid_size(s.shells, shell_threads), shell_threads, 0, stream>>>(
                                                 s, beta);
                                         }});
    loop.on(Phase::mix).add(SccStage{"scc_mix", [this, stream, tolerance = method.tol()] {
                                         // A charge criterion ends on one full solve, the
                                         // energy difference of IPEA on two.
                                         loop.check(s.state, s.depth, orbital_stream ? 1 + s.g.ipea : 0, stream);
                                         if (newton)
                                             capture_newton(stream, tolerance);
                                         mix<<<grid_size(s.shells), kDefaultBlock, 0, stream>>>(
                                             s, newton ? newton->step() : nullptr, newton ? newton->status() : nullptr);
                                     }});
    loop.add_criterion(internal::SccResidual{method.tol(), ipea ? 1e-8 * units::kHartreeInEv : 0.});
    const int pairs = static_cast<int>(n_alpha);
    // The seeds assume integer occupations. Near 1300 K the tails of the
    // Fermi function reach typical gaps and every seed would be rejected.
    constexpr double seed_width = 0.004; // kBT [Eh]
    const bool seed_charges = !ipea && s.n > linalg::EigenSolver::jacobi_limit && width < seed_width &&
                              !populations().open_shell() && pairs > 0 && pairs < s.n &&
                              method.max_iter() >= 4 * gfn1_max_history;
    if (seed_charges)
        reference_h = allocate<double>(s.n * s.n);
    loop.capture(ctx, method.max_iter(), seed_charges ? pairs : 0, method.tol());
}

// A terminal vote needs no Jacobian. Record the Newton work inside an IF
// within the SCC WHILE. The side stream is only used during build.
void internal::Gfn1Workspace::capture_newton(cudaStream_t stream, double tolerance)
{
    cudaStream_t side{};
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    const ATV::detail::ScopeExit release([side] { cudaStreamDestroy(side); });
    auto bind = [this](cudaStream_t target) {
        check_blas(cublasSetStream(blas, target));
        check_blas(cublasSetWorkspace(blas, blas_scratch, blas_bytes));
    };
    graph_capture::splice_conditional(
        stream, side, cudaGraphCondTypeIf,
        [&](auto update) { newton_gate<<<1, 1, 0, stream>>>(s.state, tolerance, update); },
        [&](auto branch, auto) {
            bind(branch);
            const auto& occ = populations();
            newton->susceptibility(blas, branch, s.offset, c, w, s.eps, occ.alpha(), occ.beta());
            newton->solve(blas, branch, s.g.gamma, s.cubic, s.q, s.out);
            newton->correct(blas, branch, s.offset, s.ao_shell, s.cubic, c, w, s.eps, occ.alpha(), occ.beta());
            bind(stream);
        });
    graph_capture::splice_conditional(
        stream, side, cudaGraphCondTypeIf,
        [&](auto reuse) { chord_rhs<<<grid_size(s.shells), kDefaultBlock, 0, stream>>>(s, newton->rhs(), reuse); },
        [&](auto branch, auto) {
            bind(branch);
            newton->apply(blas, branch);
            bind(stream);
        });
}
} // namespace ATV::cuda::semiempirical
