/// @file cuda/scf/rhf_scf_cycle.cu
/// @brief internal::RhfScfCycle — one-stage RHF helpers for cuda::scf::RHF.
///
/// The iteration loop lives on `cuda::Driver<scf::Phase>`. Each `step_*` is one
/// phase. Mix is a device CDIIS.

#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {

// Free workspace device arrays (shared destroy epilogue).
void free_workspace_device(SCFWorkspace& workspace_) {
    cudaFree(workspace_.H);
    cudaFree(workspace_.P);
    cudaFree(workspace_.P_old);
    cudaFree(workspace_.C);
    cudaFree(workspace_.eig);
    cudaFree(workspace_.work);
    cudaFree(workspace_.Hcore);
    cudaFree(workspace_.S);
    cudaFree(workspace_.X);
    cudaFree(workspace_.F_prime);
    cudaFree(workspace_.ERI);
    cudaFree(workspace_.d_shell_alpha);
    cudaFree(workspace_.d_shell_coeff);
    cudaFree(workspace_.d_shell_center);
    cudaFree(workspace_.d_shell_atom);
    cudaFree(workspace_.d_shell_L);
    cudaFree(workspace_.d_ao_shell);
    cudaFree(workspace_.d_ao_cart);
    cudaFree(workspace_.d_atom_Z);
    cudaFree(workspace_.d_atom_pos);
    cudaFree(workspace_.d_V_nuc);
    cudaFree(workspace_.d_residual);
    cudaFree(workspace_.d_converged);
    cudaFree(workspace_.d_scalar_scratch);
    cudaFree(workspace_.d_W);
    cudaFree(workspace_.d_gradient);
    cudaFree(workspace_.C_prime);
    workspace_ = {};
}

RhfScfCycle::RhfScfCycle(std::unique_ptr<RHFFockDevice> fock, int n_occ,
                         double tol, double level_shift)
    : tol_(tol), level_shift_(level_shift),
      eigen_(std::make_unique<EigenSolver>()),
      convergence_(std::make_unique<ConvergenceCheck>(tol)),
      rhf_fock_(std::move(fock)),
      rhf_density_(std::make_unique<RHFDensity>(n_occ)),
      diis_(std::make_unique<DIISMixer>(/*max_vectors=*/8, /*start_iter=*/1,
                                        level_shift)) {}

void RhfScfCycle::build(void* stream, cuda::Frame& frame,
                        bool response_reference, PolarResponse* response) {
    workspace_.response_reference = response_reference;
    SolverContext ctx{stream, frame, 0};
    rhf_fock_->build(ctx, workspace_, response);
    diis_->build(ctx, workspace_);
    eigen_->build(ctx, workspace_);
    rhf_density_->build(ctx, workspace_);
    convergence_->build(ctx, workspace_);
    control_ = std::make_unique<HfControl>(workspace_.n, 1,
                                           static_cast<cudaStream_t>(stream));
    built_ = true;
}

void RhfScfCycle::refresh(void* stream, cuda::Frame& frame, const Box& box,
                          EriPairOrder& order, const double* positions_bohr) {
    control_->begin();
    rhf_fock_->refresh({stream, frame, 0}, box, workspace_, order,
                       positions_bohr, first_error());
}

void RhfScfCycle::begin(void* stream, double gradient_limit) {
    if (!built_) {
        throw std::runtime_error(
            "cuda::scf::RHF: RhfScfCycle::begin before build()");
    }
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const size_t bytes =
        static_cast<size_t>(workspace_.n) * workspace_.n * sizeof(prec_t);
    for (auto* matrix : {workspace_.P, workspace_.P_old, workspace_.C_prime})
        ATV_CUDA_CHECK(cudaMemsetAsync(matrix, 0, bytes, cu_stream));
    diis_->reset();
    convergence_->reset(stream, gradient_limit);
}

void RhfScfCycle::step_fock(void* stream, cuda::Frame& frame, int step) {
    rhf_fock_->step({stream, frame, step}, workspace_);
}

void RhfScfCycle::step_mix(void* stream, cuda::Frame& frame, int step) {
    diis_->step({stream, frame, step}, workspace_, nullptr, nullptr,
                &control_->status()->polishing);
}

void RhfScfCycle::step_diagonalize(void* stream, cuda::Frame& frame, int step) {
    eigen_->enqueue({stream, frame, step}, workspace_, first_error());
}

void RhfScfCycle::step_density(void* stream, cuda::Frame& frame, int step) {
    rhf_density_->step({stream, frame, step}, workspace_);
}

void RhfScfCycle::step_check(void* stream, cuda::Frame& frame, int step) {
    convergence_->step({stream, frame, step}, workspace_, diis_->error());
    control_->accept(workspace_, nullptr, &frame.scalars->energy, step);
}

void RhfScfCycle::detach_reference(SCFWorkspace& reference) {
    // TS consumes the converged density and shell-to-atom mapping together
    // with the same orbitals and ERIs as TDA.
    if (workspace_.device_sp_shells) {
        reference.device_sp_shells = true;
        reference.natm = workspace_.natm;
        reference.n_prim = workspace_.n_prim;
        std::swap(reference.P, workspace_.P);
        std::swap(reference.d_atom_pos, workspace_.d_atom_pos);
        std::swap(reference.d_atom_Z, workspace_.d_atom_Z);
        std::swap(reference.d_shell_atom, workspace_.d_shell_atom);
    }
    reference.n = workspace_.n;
    reference.n_occ = workspace_.n_occ;
    reference.n_shells = workspace_.n_shells;
    std::swap(reference.C, workspace_.C);
    std::swap(reference.eig, workspace_.eig);
    std::swap(reference.ERI, workspace_.ERI);
    std::swap(reference.d_shell_alpha, workspace_.d_shell_alpha);
    std::swap(reference.d_shell_coeff, workspace_.d_shell_coeff);
    std::swap(reference.d_shell_center, workspace_.d_shell_center);
    std::swap(reference.d_shell_L, workspace_.d_shell_L);
    std::swap(reference.d_ao_shell, workspace_.d_ao_shell);
    std::swap(reference.d_ao_cart, workspace_.d_ao_cart);
}

void RhfScfCycle::destroy() {
    convergence_->destroy();
    rhf_density_->destroy();
    eigen_->destroy();
    diis_->destroy();
    rhf_fock_->destroy(workspace_);
    control_.reset();
    free_workspace_device(workspace_);
    built_ = false;
}

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
