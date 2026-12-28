/// @file cuda/scf/internal/convergence_check.cuh
/// @brief Density convergence and physical HF convergence measurements.
///
/// **Internal SCF helper.** Does NOT inherit `cuda::Component` and is
/// never registered into a `Driver` Plan. Owned by `the concrete method (cuda::scf::RHF) private cycle`,
/// which drives its `build` / `step` / `destroy` lifecycle directly.
///
/// An iteration is converged when the density change, the energy change and
/// the pre-extrapolation Fock commutator are all small. Norms, energy history
/// and the decision stay on the device; `HfControl` acts on the flag.
///
/// @see the concrete method (cuda::scf::RHF) private cycle for the inner solver that owns this helper
/// @see internal::HfControl for the acceptance built on this flag
#pragma once

#include "atomiverse/cuda/scf/internal/solver_context.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {
namespace internal {

/// @brief Density, energy and orbital-gradient convergence of one HF solve.
class ConvergenceCheck {
  public:
    /// @brief Construct convergence checker.
    /// @param tol Frobenius-norm tolerance for convergence [dimensionless].
    explicit ConvergenceCheck(double tol) : tol_(tol) {}

    /// @brief Allocate cuBLAS handle.
    /// @param ctx Build context (CUDA stream + device frame).
    /// @param ws SCF electronic-structure workspace.
    void build(const SolverContext& ctx, SCFWorkspace& ws);

    /// @brief HF acceptance requires density, energy and unmixed orbital error.
    ///
    /// The error matrices are the pre-extrapolation CDIIS commutators
    /// X^T(FPS-SPF)X. Energy must change by less than tol [Hartree], the
    /// combined error norm by less than sqrt(tol) or the tighter RHF limit,
    /// and the density change must also remain below the CUDA density tol.
    /// A tol below the rounding of the energy or of an n×n density counts as
    /// that rounding.
    /// All measurements/history remain on device.
    void step(const SolverContext& ctx, SCFWorkspace& ws,
              const prec_t* error_alpha, const prec_t* error_beta = nullptr,
              const prec_t* density_beta = nullptr,
              const prec_t* old_density_beta = nullptr);

    /// @brief Reset device energy history before an independent HF solve.
    /// @param gradient_limit Optional RHF occupied–virtual gradient limit [Ha].
    void reset(void* stream, double gradient_limit = 0);

    /// @brief Free cuBLAS handle.
    /// @param ctx Destroy context (CUDA stream + device frame).
    /// @param ws SCF electronic-structure workspace.
    void destroy();

  private:
    double tol_;                    ///< Convergence tolerance (Frobenius norm).
    double orbital_limit_ = 0;      ///< Physical commutator norm limit [Ha].
    void* cublas_handle_ = nullptr; ///< cuBLAS handle.
    prec_t* d_difference_ = nullptr; ///< Reused alpha/beta density difference.
    prec_t* d_metrics_ =
        nullptr; ///< Previous E[eV], density/error norms, dE[Ha].
    int n_ = 0;
};

} // namespace internal
} // namespace scf
} // namespace cuda
} // namespace ATV
