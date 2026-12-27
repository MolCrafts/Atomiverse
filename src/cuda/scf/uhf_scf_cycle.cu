/// @file cuda/scf/uhf_scf_cycle.cu
/// @brief One-stage UHF helpers. The loop is cuda::scf::UHF.

#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/internal/convergence_check.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include "atomiverse/cuda/scf/internal/uhf_density.cuh"
#include "atomiverse/cuda/scf/internal/uhf_fock.cuh"
#include "atomiverse/cuda/scf/internal/uhf_guess.cuh"
#include "cublas_dispatch.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
namespace {

#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
struct Replay {
    cudaStream_t body{}, branch{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~Replay() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (branch)
            cudaStreamDestroy(branch);
        if (body)
            cudaStreamDestroy(body);
    }
};

__global__ void choose_mix(const UhfProgress* state, int variant,
                           cudaGraphConditionalHandle gate) {
    cudaGraphSetConditional(gate, state->polish ? variant == 0
                                                : variant == state->variant);
}

__global__ void advance_cycle(UhfProgress* state, const int* candidate,
                              UhfAcceptance criterion, int cap,
                              cudaGraphConditionalHandle loop) {
    state->decision = criterion.judge(state->polish, *candidate, state->info);
    state->advance(*candidate);
    cudaGraphSetConditional(loop, state->count < cap
                                      && state->decision.result()
                                             == Verdict::Continue);
}
#endif

void swap_beta(SCFWorkspace& ws, UhfBeta& b) {
    std::swap(ws.H, b.H);
    std::swap(ws.P, b.P);
    std::swap(ws.P_old, b.P_old);
    std::swap(ws.C, b.C);
    std::swap(ws.C_prime, b.C_prime);
    std::swap(ws.eig, b.eig);
    std::swap(ws.work, b.work);
    std::swap(ws.F_prime, b.F_prime);
    std::swap(ws.n_occ, b.n_occ);
}

struct BetaGuard {
    SCFWorkspace& ws;
    UhfBeta& b;
    explicit BetaGuard(SCFWorkspace& ws_in, UhfBeta& b_in)
        : ws(ws_in), b(b_in) {
        swap_beta(ws, b);
    }
    ~BetaGuard() { swap_beta(ws, b); }
};

void free_beta(UhfBeta& b) {
    cudaFree(b.H);
    cudaFree(b.P);
    cudaFree(b.P_old);
    cudaFree(b.C);
    cudaFree(b.C_prime);
    cudaFree(b.eig);
    cudaFree(b.work);
    cudaFree(b.F_prime);
    b = {};
}

void free_workspace(SCFWorkspace& ws) {
    cudaFree(ws.H0);
    cudaFree(ws.H);
    cudaFree(ws.P);
    cudaFree(ws.P_old);
    cudaFree(ws.C);
    cudaFree(ws.eig);
    cudaFree(ws.work);
    cudaFree(ws.Hcore);
    cudaFree(ws.S);
    cudaFree(ws.X);
    cudaFree(ws.F_prime);
    cudaFree(ws.ERI);
    cudaFree(ws.d_shell_alpha);
    cudaFree(ws.d_shell_coeff);
    cudaFree(ws.d_shell_center);
    cudaFree(ws.d_shell_atom);
    cudaFree(ws.d_shell_L);
    cudaFree(ws.d_ao_shell);
    cudaFree(ws.d_ao_cart);
    cudaFree(ws.d_atom_Z);
    cudaFree(ws.d_atom_pos);
    cudaFree(ws.d_V_nuc);
    cudaFree(ws.d_residual);
    cudaFree(ws.d_converged);
    cudaFree(ws.d_scalar_scratch);
    cudaFree(ws.d_W);
    cudaFree(ws.d_gradient);
    cudaFree(ws.C_prime);
    ws = {};
}

} // namespace

UhfScfCycle::UhfScfCycle(int n_shells, int n_ao, int n_prim,
                         const double* alpha_mol, const double* coeff_mol,
                         const int* L_mol, const int* atom_of_mol, int n_alpha,
                         int n_beta, double tol, int max_iter,
                         double level_shift, const int* atomic_numbers,
                         int natm) {
    (void)max_iter;
    if (n_alpha < 0 || n_beta < 0) {
        throw std::invalid_argument(
            "cuda::scf::UHF: n_alpha and n_beta must be >= 0 (got "
            + std::to_string(n_alpha) + ", " + std::to_string(n_beta) + ").");
    }
    if (n_shells < 1 || n_ao < 1 || n_prim < 1) {
        throw std::invalid_argument(
            "cuda::scf::UHF: n_shells, n_ao, n_prim must be >= 1");
    }
    eigen_ = std::make_unique<EigenSolver>();
    diis_alpha_ =
        std::make_unique<DIISMixer>(UhfProgress::history, 1, level_shift);
    diis_beta_ =
        std::make_unique<DIISMixer>(UhfProgress::history, 1, level_shift);
    fock_ = std::make_unique<UHFFockDevice>(n_shells, n_ao, n_prim, alpha_mol,
                                            coeff_mol, L_mol, atom_of_mol,
                                            n_alpha, n_beta);
    density_ = std::make_unique<UHFDensity>();
    convergence_ = std::make_unique<ConvergenceCheck>(tol, false);
    guess_ = std::make_unique<UhfMinaoGuess>(atomic_numbers, natm);
}

UhfScfCycle::~UhfScfCycle() = default;

void UhfScfCycle::build(void* stream, cuda::Frame& frame, EriPairOrder& order,
                        const double* positions_bohr) {
    SolverContext ctx{stream, frame, 0};
    fock_->build(ctx, workspace_, beta_, order, positions_bohr);
    diis_alpha_->build(ctx, workspace_);
    {
        BetaGuard guard(workspace_, beta_);
        diis_beta_->build(ctx, workspace_);
    }
    eigen_->build(ctx, workspace_);
    density_->build(ctx, workspace_);
    convergence_->build(ctx, workspace_);
    guess_->build(workspace_, static_cast<cudaStream_t>(stream));
    ATV_CUDA_CHECK(cuda::device_malloc(&progress_, sizeof(UhfProgress)));
    built_ = true;
}

void UhfScfCycle::begin(void* stream) {
    if (!built_) {
        throw std::runtime_error(
            "cuda::scf::UHF: UhfScfCycle::begin before build()");
    }
    auto cu = static_cast<cudaStream_t>(stream);
    workspace_.converged = false;
    workspace_.iteration = 0;
    ATV_CUDA_CHECK(cudaMemsetAsync(workspace_.d_converged, 0, sizeof(int), cu));
    const size_t bytes =
        static_cast<size_t>(workspace_.n * workspace_.n) * sizeof(prec_t);
    if (workspace_.P)
        cudaMemsetAsync(workspace_.P, 0, bytes, cu);
    if (beta_.P)
        cudaMemsetAsync(beta_.P, 0, bytes, cu);
    if (diis_alpha_)
        diis_alpha_->reset();
    if (diis_beta_)
        diis_beta_->reset();
    convergence_->reset(stream);
    guess_->seed(workspace_, beta_.P, cu);
}

void UhfScfCycle::promote(void* stream, int from, int to) {
    diis_alpha_->reset();
    diis_beta_->reset();
    convergence_->reset(stream);
    delta->promote(static_cast<cublasHandle_t>(density_->handle()), workspace_,
                   beta_, from, to);
}

void UhfScfCycle::step_fock(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step, blas_workspace_};
    fock_->step(ctx, workspace_, beta_);
}

void UhfScfCycle::step_mix(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step, blas_workspace_};
    auto other = workspace_;
    auto beta_view = beta_;
    swap_beta(other, beta_view);
    if (delta) {
        delta->mix(*diis_alpha_, *diis_beta_, ctx, workspace_, other);
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
    } else if (mix_branch_) {
        auto body = static_cast<cudaStream_t>(stream);
        for (int variant = 0; variant <= UhfProgress::last_variant; ++variant) {
            graph_capture::splice_conditional(
                body, static_cast<cudaStream_t>(mix_branch_),
                cudaGraphCondTypeIf,
                [&](cudaGraphConditionalHandle gate) {
                    choose_mix<<<1, 1, 0, body>>>(progress_, variant, gate);
                },
                [&](cudaStream_t branch, cudaGraphConditionalHandle) {
                    SolverContext mix{branch, frame, variant ? variant : step,
                                      blas_workspace_};
                    if (variant) {
                        diis_alpha_->step(mix, workspace_, diis_beta_.get(),
                                          &other);
                    } else {
                        diis_alpha_->canonicalize(mix, workspace_);
                        diis_beta_->canonicalize(mix, other);
                    }
                });
        }
#endif
    } else {
        // Both Focks contain J[P_alpha + P_beta]. Extrapolate the pair
        // with one set of weights so they retain the same Coulomb field.
        diis_alpha_->step(ctx, workspace_, diis_beta_.get(), &other);
    }
}

void UhfScfCycle::step_diagonalize(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step, blas_workspace_};
    auto solve = [&](int offset) {
        auto& ws = workspace_;
        if (delta) {
            delta->diagonalize(*eigen_, ctx, ws);
            return;
        }
        const int n = ws.n;
        auto* status = progress_->info + offset;
        if (step == 0 || n <= EigenSolver::library_limit) {
            eigen_->launch(ctx, ws, status);
            return;
        }

        // Jacobi needs fewer sweeps in the preceding orbital basis Q.
        // P_old is dead between the convergence check and density rebuild.
        auto handle = static_cast<cublasHandle_t>(density_->handle());
        detail::bind_stream(handle, ctx);
        auto product = [&](cublasOperation_t op, const double* left,
                           const double* right, double* out, double scale = 1.,
                           double accumulate = 0.) {
            if (cublasDgemm(handle, op, CUBLAS_OP_N, n, n, n, &scale, left, n,
                            right, n, &accumulate, out, n)
                != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("CUDA UHF orbital rotation failed");
        };
        product(CUBLAS_OP_N, ws.H, ws.C_prime, ws.F_prime);
        product(CUBLAS_OP_T, ws.C_prime, ws.F_prime, ws.H);
        eigen_->launch(ctx, ws, status);
        product(CUBLAS_OP_N, ws.C_prime, ws.C, ws.P_old);
        // One polar refinement U <- U(3I-U^T U)/2 removes first-order
        // loss of orthogonality from repeated changes of basis.
        product(CUBLAS_OP_T, ws.P_old, ws.P_old, ws.F_prime);
        ATV_CUDA_CHECK(cudaMemcpyAsync(ws.C, ws.P_old, n * n * sizeof(double),
                                       cudaMemcpyDeviceToDevice,
                                       static_cast<cudaStream_t>(stream)));
        product(CUBLAS_OP_N, ws.P_old, ws.F_prime, ws.C, -0.5, 1.5);
    };
    solve(0);
    BetaGuard guard(workspace_, beta_);
    solve(2);
}

void UhfScfCycle::step_density(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step, blas_workspace_};
    density_->step(ctx, workspace_, beta_, delta);
}

void UhfScfCycle::step_check(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step, blas_workspace_};
    convergence_->step_hf(ctx, workspace_, diis_alpha_->error(),
                          diis_beta_->error(), beta_.P, beta_.P_old);
    if (delta)
        delta->check(ctx, workspace_, beta_);
}

UhfProgress UhfScfCycle::replay(void* stream,
                                const std::function<void(void*, int)>& dispatch,
                                UhfAcceptance criterion, int cap,
                                double gradient_limit) {
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
    if (cap <= 0)
        throw std::invalid_argument("CUDA UHF requires positive max_iter");
    auto cu = static_cast<cudaStream_t>(stream);
    ATV_CUDA_CHECK(
        cuda::device_malloc(&blas_workspace_, SolverContext::blas_bytes));
    Replay capture;
    ATV_CUDA_CHECK(
        cudaStreamCreateWithFlags(&capture.body, cudaStreamNonBlocking));
    ATV_CUDA_CHECK(
        cudaStreamCreateWithFlags(&capture.branch, cudaStreamNonBlocking));
    UhfProgress result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(progress_, &result, sizeof(result),
                                   cudaMemcpyHostToDevice, cu));
    convergence_->reset(stream, gradient_limit);
    ATV_CUDA_CHECK(
        cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal));
    try {
        dispatch(cu, 0);
        graph_capture::splice_conditional(
            cu, capture.body, cudaGraphCondTypeWhile,
            [&](cudaGraphConditionalHandle loop) {
                advance_cycle<<<1, 1, 0, cu>>>(
                    progress_, workspace_.d_converged, criterion, cap, loop);
            },
            [&](cudaStream_t body, cudaGraphConditionalHandle loop) {
                mix_branch_ = capture.branch;
                dispatch(body, 1);
                mix_branch_ = nullptr;
                advance_cycle<<<1, 1, 0, body>>>(
                    progress_, workspace_.d_converged, criterion, cap, loop);
            });
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        mix_branch_ = nullptr;
        cudaStreamEndCapture(cu, &capture.graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamEndCapture(cu, &capture.graph));
    ATV_CUDA_CHECK(cudaGraphInstantiate(&capture.exec, capture.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(capture.exec, cu));
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, progress_, sizeof(result),
                                   cudaMemcpyDeviceToHost, cu));
    ATV_CUDA_CHECK(cudaStreamSynchronize(cu));
    workspace_.iteration = result.count - 1;
    workspace_.converged = result.decision.result() == Verdict::Converged;
    return result;
#else
    throw std::runtime_error("UHF requires CUDA 12.4 conditional graphs");
#endif
}

double UhfScfCycle::spin_square(void* stream) const {
    auto& ws = workspace_;
    const int a = ws.n_occ, b = beta_.n_occ;
    const double m = 0.5 * (a - b);
    double overlap = 0;
    if (a && b) {
        // C = X C' and X^T S X = I. The occupied overlap therefore
        // needs only one contraction in the orthonormal basis.
        auto handle = static_cast<cublasHandle_t>(density_->handle());
        const double one = 1, zero = 0;
        if (cublasSetStream(handle, static_cast<cudaStream_t>(stream))
                != CUBLAS_STATUS_SUCCESS
            || cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, a, b, ws.n, &one,
                           ws.C_prime, ws.n, beta_.C_prime, ws.n, &zero,
                           ws.F_prime, a)
                   != CUBLAS_STATUS_SUCCESS
            || cublasDdot(handle, a * b, ws.F_prime, 1, ws.F_prime, 1, &overlap)
                   != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("CUDA UHF occupied overlap failed");
    }
    return m * m + 0.5 * (a + b) - overlap;
}

void UhfScfCycle::destroy(void* stream, cuda::Frame& frame) {
    SolverContext ctx{stream, frame, 0};
    if (density_)
        density_->destroy(ctx, workspace_);
    if (eigen_)
        eigen_->destroy(ctx, workspace_);
    if (diis_beta_) {
        BetaGuard guard(workspace_, beta_);
        diis_beta_->destroy(ctx, workspace_);
    }
    if (diis_alpha_)
        diis_alpha_->destroy(ctx, workspace_);
    if (fock_)
        fock_->destroy(ctx, workspace_);
    if (convergence_)
        convergence_->destroy(ctx, workspace_);
    cudaFree(blas_workspace_);
    blas_workspace_ = nullptr;
    cudaFree(progress_);
    progress_ = nullptr;
    free_beta(beta_);
    free_workspace(workspace_);
    built_ = false;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
