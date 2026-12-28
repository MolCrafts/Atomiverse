/// @file cuda/scf/internal/eigen_solver.cuh
/// @brief internal::EigenSolver -- device symmetric eigendecomposition.
///
/// **Internal SCF helper.** Does NOT inherit `cuda::Component` and is
/// never registered into a `Driver` Plan. Owned by `the concrete method (cuda::scf::RHF) private cycle`,
/// which drives its `build` / `step` / `destroy` lifecycle directly.
///
/// Diagonalizes the effective Hamiltonian H each SCF iteration:
///   H * C = C * diag(eig)
///
/// Uses sorted FP64 cuSOLVER batched Jacobi through order 32 and a
/// device-controlled cyclic Jacobi kernel above it. The host waits for neither:
/// each solve leaves its status in device memory.
///
/// @see the concrete method (cuda::scf::RHF) private cycle for the inner solver that owns this helper
/// @see internal::Hamiltonian for the helper that builds H
#pragma once

#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include <cstddef>

#include "atomiverse/cuda/scf/internal/solver_context.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {

/// @brief Symmetric eigendecomposition of `ws.H`.
///
/// `build()` reserves the scratch of the selected solver. `enqueue()`
/// diagonalizes the lower triangle of H, with eigenvalues in `ws.eig` and
/// eigenvectors in `ws.C`.
class EigenSolver {
  public:
    /// @brief Reserve library/global scratch.
    /// @param ctx Build context (CUDA stream + device frame).
    /// @param ws SCF electronic-structure workspace.
    void build(const SolverContext& ctx, SCFWorkspace& ws);

    /// @brief Enqueue one solve.
    /// @param first_error Optional device word, zeroed once per run, that keeps
    ///        the first nonzero status.
    /// @return Two device status words, valid until the next solve.
    const int* enqueue(const SolverContext& ctx, SCFWorkspace& ws,
                       int* first_error = nullptr);

    /// @brief Enqueue with two device status words owned by the caller.
    void launch(const SolverContext& ctx, SCFWorkspace& ws, int* status,
                int* first_error = nullptr);
    static constexpr int jacobi_limit = linalg::EigenSolver::jacobi_limit;

    /// @brief Free cuSOLVER handle and workspace.
    /// @param ctx Destroy context (CUDA stream + device frame).
    /// @param ws SCF electronic-structure workspace.
    void destroy();

    /// @brief Global device workspace reserved in setup [bytes].
    /// @return Library or Jacobi scratch, excluding SCF matrices.
    std::size_t device_workspace_bytes() const {
        return solver_.device_workspace_bytes();
    }

  private:
    linalg::EigenSolver solver_;
    int* d_info_ = nullptr; ///< Status of the last enqueued solve.
};

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
