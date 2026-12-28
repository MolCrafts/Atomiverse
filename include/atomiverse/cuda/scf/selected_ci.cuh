#pragma once

#include "atomiverse/cpu/scf/selected_ci.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <cuda_runtime.h>

namespace ATV::cuda::scf {
class RHF;

/// @brief Device-resident variational selected CI for closed-shell RHF.
/// Requires CUDA 12.4 or newer. The Jacobi projection supports up to 32 columns.
class SelectedCI {
  public:
    /// @brief Borrow the reference for the lifetime of this method.
    /// @param rhf Real closed-shell reference.
    explicit SelectedCI(RHF& rhf) : rhf_(rhf) {}
    double select_cutoff = 1e-3;   ///< Weighted integral threshold [Ha].
    double ci_coeff_cutoff = 1e-4; ///< Spin marginal norm threshold.
    double tol = 1e-12;            ///< Final Davidson energy tolerance [Ha].
    double start_tol = 3e-4;       ///< Initial adaptive tolerance [Ha].
    double tol_decay_rate = 0.3;   ///< Tolerance multiplier per macrocycle.
    double level_shift = 1e-3;     ///< Davidson denominator shift [Ha].
    int max_space = 12;            ///< Maximum Davidson basis dimension (2–32).
    int max_cycle = 100;           ///< Maximum iterations per diagonalization.
    /// @brief Capacity per spin (1–4096). Storage scales quadratically.
    int max_strings = 512;
    /// @brief Solve and publish the correlated energy in the Frame's units.
    /// @param frame Molecular geometry and species in the run's units.
    /// @return Energies [Ha] and selected state. Throws on nonconvergence.
    cpu::scf::SelectedCIResult calc_energy(cpu::Frame& frame);

    /// @brief Canonical coefficients used for determinant phases.
    /// @return AO-by-MO matrix in column-major order after success (dimensionless).
    std::span<const double> orbitals() const { return orbitals_; }

  private:
    friend class RHF;
    void solve_(const SCFWorkspace& ws, cudaStream_t stream);
    RHF& rhf_;
    cpu::scf::SelectedCIResult result_{};
    std::vector<double> orbitals_;
};
} // namespace ATV::cuda::scf
