#pragma once

#include "atomiverse/cpu/scf/selected_ci.h"
#include "atomiverse/cuda/scf/internal/post_hf.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::scf
{
class RHF;

/// @brief Device-resident variational selected CI for closed-shell RHF.
/// Requires CUDA 12.4 or newer. The Jacobi projection supports up to 32 columns.
class SelectedCI : public cpu::scf::internal::AdaptiveSelection<32>, private internal::PostHF
{
  public:
    /// @brief Borrow the reference for the lifetime of this method.
    /// @param rhf Real closed-shell reference.
    explicit SelectedCI(RHF& rhf) : rhf_(rhf) {}
    /// @brief Solve and publish the correlated energy in the Frame's units.
    /// @param frame Molecular geometry and species in the run's units.
    /// @return Energies [Ha] and selected state. Throws on nonconvergence.
    cpu::scf::SelectedCIResult calc_energy(cpu::Frame& frame);

    /// @brief Canonical coefficients used for determinant phases.
    /// @return AO-by-MO matrix in column-major order after success (dimensionless).
    [[nodiscard]] std::span<const double> orbitals() const { return orbitals_; }

  private:
    void prepare(const SCFWorkspace& /*ws*/, const internal::UhfBeta* /*beta*/, cuda::Context& /*ctx*/,
                 cuda::Frame& /*frame*/, bool /*nested*/) override
    {
    }
    void evaluate(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& frame) override;
    RHF& rhf_;
    cpu::scf::SelectedCIResult result_{};
    std::vector<double> orbitals_;
};
} // namespace ATV::cuda::scf
