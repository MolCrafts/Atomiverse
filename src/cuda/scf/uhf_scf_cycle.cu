/// @file cuda/scf/uhf_scf_cycle.cu
/// @brief One-stage UHF helpers. The loop is cuda::scf::UHF.

#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/scf/internal/convergence_check.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "atomiverse/cuda/scf/internal/diis_mixer.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/internal/uhf_density.cuh"
#include "atomiverse/cuda/scf/internal/uhf_fock.cuh"
#include "atomiverse/cuda/scf/internal/uhf_guess.cuh"
#include "cublas_dispatch.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {
namespace {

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

} // namespace

UhfScfCycle::UhfScfCycle(int n_shells, int n_ao, int n_prim,
                         const double* alpha_mol, const double* coeff_mol,
                         const int* L_mol, const int* atom_of_mol, int n_alpha,
                         int n_beta, double tol, double level_shift,
                         const int* atomic_numbers, int natm)
    : tol_(tol), level_shift_(level_shift) {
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
    diis_alpha_ = std::make_unique<DIISMixer>(8, 1, level_shift_);
    diis_beta_ = std::make_unique<DIISMixer>(8, 1, level_shift_);
    fock_ = std::make_unique<UHFFockDevice>(n_shells, n_ao, n_prim, alpha_mol,
                                            coeff_mol, L_mol, atom_of_mol,
                                            n_alpha, n_beta);
    density_ = std::make_unique<UHFDensity>();
    convergence_ = std::make_unique<ConvergenceCheck>(tol);
    guess_ = std::make_unique<UhfMinaoGuess>(atomic_numbers, natm);
}

UhfScfCycle::~UhfScfCycle() = default;

void UhfScfCycle::build(void* stream, cuda::Frame& frame) {
    SolverContext ctx{stream, frame, 0};
    fock_->build(ctx, workspace_, beta_);
    diis_alpha_->build(ctx, workspace_);
    {
        BetaGuard guard(workspace_, beta_);
        diis_beta_->build(ctx, workspace_);
    }
    eigen_->build(ctx, workspace_);
    density_->build(ctx, workspace_);
    convergence_->build(ctx, workspace_);
    guess_->build(workspace_, static_cast<cudaStream_t>(stream));
    control_ = std::make_unique<HfControl>(workspace_.n, 2,
                                           static_cast<cudaStream_t>(stream));
    built_ = true;
}

void UhfScfCycle::refresh(void* stream, cuda::Frame& frame, const Box& box,
                          EriPairOrder& order, const double* positions_bohr) {
    control_->begin();
    fock_->refresh({stream, frame, 0}, box, workspace_, order, positions_bohr,
                   &control_->status()->failed);
}

void UhfScfCycle::begin(void* stream) {
    if (!built_) {
        throw std::runtime_error(
            "cuda::scf::UHF: UhfScfCycle::begin before build()");
    }
    auto cu = static_cast<cudaStream_t>(stream);
    const size_t bytes =
        static_cast<size_t>(workspace_.n) * workspace_.n * sizeof(prec_t);
    for (auto* matrix : {workspace_.P, workspace_.P_old, workspace_.C_prime,
                         beta_.P, beta_.P_old, beta_.C_prime})
        ATV_CUDA_CHECK(cudaMemsetAsync(matrix, 0, bytes, cu));
    diis_alpha_->reset();
    diis_beta_->reset();
    convergence_->reset(stream);
    guess_->seed(workspace_, beta_.P, cu, &control_->status()->failed);
}

void UhfScfCycle::promote(void* stream, int from, int to) {
    control_->begin();
    diis_alpha_->reset();
    diis_beta_->reset();
    convergence_->reset(stream);
    delta->promote(static_cast<cublasHandle_t>(density_->handle()), workspace_,
                   beta_, from, to);
}

void UhfScfCycle::step_fock(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step};
    fock_->step(ctx, workspace_, beta_);
}

void UhfScfCycle::step_mix(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step};
    auto other = workspace_;
    auto beta_view = beta_;
    swap_beta(other, beta_view);
    // Both Focks contain J[P_alpha + P_beta]. Extrapolate the pair with one
    // set of weights so they retain the same Coulomb field.
    diis_alpha_->step(ctx, workspace_, diis_beta_.get(), &other,
                      &control_->status()->polishing);
}

void UhfScfCycle::step_diagonalize(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step};
    int* first_error = &control_->status()->failed;
    eigen_->enqueue(ctx, workspace_, first_error);
    BetaGuard guard(workspace_, beta_);
    eigen_->enqueue(ctx, workspace_, first_error);
}

void UhfScfCycle::step_density(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step};
    density_->step(ctx, workspace_, beta_, delta);
}

void UhfScfCycle::step_check(void* stream, cuda::Frame& frame, int step) {
    SolverContext ctx{stream, frame, step};
    convergence_->step(ctx, workspace_, diis_alpha_->error(),
                       diis_beta_->error(), beta_.P, beta_.P_old);
    control_->accept(workspace_, &beta_, &frame.scalars->energy, step);
    if (delta)
        delta->keep_occupations(control_->status(), step);
}

void UhfScfCycle::destroy() {
    if (density_)
        density_->destroy();
    if (eigen_)
        eigen_->destroy();
    if (diis_beta_)
        diis_beta_->destroy();
    if (diis_alpha_)
        diis_alpha_->destroy();
    if (fock_)
        fock_->destroy(workspace_);
    if (convergence_)
        convergence_->destroy();
    control_.reset();
    free_beta(beta_);
    free_workspace_device(workspace_);
    built_ = false;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
