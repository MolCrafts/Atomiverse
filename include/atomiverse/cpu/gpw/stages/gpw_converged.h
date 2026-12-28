/// @file cpu/gpw/stages/gpw_converged.h
/// @brief GpwConverged — Criterion at `gpw::Phase::check` for GPW SCF.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/gpw/internal/diis_gate.h"
#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"

namespace ATV::cpu::gpw
{

/// Residual of one orbital-transformation step and the limit it must stay below
/// [Ha]. An infinite limit leaves the decision to the energy change.
using OtResidual = std::pair<double, double>;

/// @brief GPW convergence Criterion: energy change and residual.
///
/// The KS stage publishes the energy and the residual; this Criterion alone
/// holds them against the thresholds. The later stages ask the same `accepts()`
/// whether to keep the density that produced the current Hamiltonian.
class GpwConverged : public cpu::Criterion
{
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    /// @param previous Energy of the previous iteration [Ha]; NaN at the first.
    /// @param energy Energy of this iteration [Ha].
    /// @param residual Residual of this iteration [Ha].
    /// @param tol Energy change threshold [Ha].
    /// @param residual_tol Residual threshold [Ha].
    /// @param respect_nostop Honour the `ATV_GPW_NOSTOP` debug variable.
    GpwConverged(const double& previous, const double& energy, const double& residual, const double& tol,
                 const double& residual_tol, bool respect_nostop = true)
        : previous_(previous), energy_(energy), residual_(residual), tol_(tol), residual_tol_(residual_tol),
          respect_nostop_(respect_nostop)
    {
    }

    /// @brief Component identifier / stop reason.
    /// @return `"gpw_converged"`.
    [[nodiscard]] std::string name() const override { return "gpw_converged"; }

    /// @brief Bind to `gpw::Phase::check` (nothing is measured there).
    /// @return Single binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::gpw::Phase::check, 0)};
    }

    /// @brief No-op: the KS stage publishes the values.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Hold the published values against the thresholds.
    /// @return Whether both are met.
    [[nodiscard]] bool accepts() const
    {
        if (respect_nostop_ && ATV::detail::environment("ATV_GPW_NOSTOP") != nullptr)
            return false;
        return ATV::gpw::internal::diis_gate(previous_, energy_, residual_, tol_, residual_tol_);
    }

    /// @brief Judge the iteration.
    /// @return `Converged` when `accepts()`, else `Continue`.
    ATV::Verdict verdict(const cpu::LoopState& /*state*/) override
    {
        return accepts() ? ATV::Verdict::Converged : ATV::Verdict::Continue;
    }

  private:
    const double& previous_;
    const double& energy_;
    const double& residual_;
    const double& tol_;
    const double& residual_tol_;
    bool respect_nostop_; ///< False for OT, which ignores the variable.
};

} // namespace ATV::cpu::gpw
