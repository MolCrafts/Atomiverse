/// @file cpu/component/criterion.h
/// @brief cpu::Criterion — termination as a Component kind.
///
/// A `Criterion` is a Component that also answers, after every iteration of the loop it is registered
/// on, whether the loop should stop: `Continue`, `Converged` or `Stop`. The driver polls every
/// registered criterion. Any Stop aborts; success requires every convergence requirement on every
/// rank to be satisfied, and stop-only guards are neutral for success. Only the driver writes
/// `converged` / `stop_requested`.
///
/// A criterion can bind a phase to measure: SCF's `ScfConverged` binds `scf::Phase::check` to read the
/// energy change and the DIIS residual that it then judges. One that only judges (the built-ins in
/// `cpu/driver/criteria.h`) declares no `default_bindings()`.
///
/// `verdict()` sees a `LoopState` and never a phase, so one criterion serves every workflow.
///
/// ## MPI
///
/// The driver reduces the verdicts across the ranks: ranks that disagree about when to stop would
/// deadlock at the next collective. Write `verdict()` as if the process were alone.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu
{

class StressTarget;

/// @brief Everything a criterion is allowed to look at.
struct LoopState
{
    BigInt iteration = 0;              ///< 0-based index of the iteration just completed.
    const cpu::Frame& frame;           ///< The system state as it now stands.
    const cpu::Context& runtime;       ///< Execution context (threads, MPI, service slices).
    const ConvergenceMetrics& metrics; ///< What this loop's components measured. @see core/verdict.h
    /// Component pressures selected by this loop's cell optimizer, if any.
    const StressTarget* stress_target = nullptr;
};

/// @brief A termination criterion: a Component the driver polls once per iteration.
class Criterion : public Component
{
  public:
    /// @brief Whether this criterion is a requirement for successful convergence.
    ///
    /// Stop-only guards retain the default false: Continue is neutral and Stop
    /// aborts. A convergence criterion overrides this with true; its Continue
    /// blocks success. Returning Converged without declaring this capability is
    /// a contract error. The declaration must stay fixed while registered.
    /// @return True for a convergence requirement, false for a stop-only guard.
    [[nodiscard]] virtual bool contributes_to_convergence() const { return false; }

    /// @brief Judge the iteration just completed.
    ///
    /// Non-const (a criterion may update its own measurement state), takes the
    /// loop's read-only `LoopState`. Only RETURNS a verdict — it cannot write
    /// the loop's status; the driver composes the returned verdicts and writes
    /// convergence itself.
    /// @param state Iteration index, frame, context, metrics.
    /// @return `Continue`, `Converged` or `Stop`. @see ATV::Verdict
    virtual ATV::Verdict verdict(const cpu::LoopState& state) = 0;
};

} // namespace ATV::cpu
