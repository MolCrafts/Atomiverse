/// @file core/iteration_status.h
/// @brief IterationStatus — one loop's outcome, owned by the loop.
///
///   - **converged** — the loop terminated successfully. Written only by the driver,
///     from the reduced verdict of its `Criterion`s.
///   - **stop_requested** — explicit early termination, requested by a component
///     (a NaN detector, a wall-time guard, a user interrupt) or a criterion.
///   - **reason** — which criterion ended the loop, for logs and diagnostics.
///
/// Each loop node owns its own `IterationStatus`. The Context borrows a pointer to that of the active
/// loop (`Context::loop`, a `LoopServices` slice), so a nested loop cannot stop the loop above it.
#pragma once

#include <string>

namespace ATV
{

/// @brief One loop's iteration status. Owned by the loop node; borrowed by the Context.
struct IterationStatus
{
    bool converged = false;      ///< Optimizer normal success.
    bool stop_requested = false; ///< Explicit early termination.
    std::string reason;          ///< Human-readable detail.

    /// @brief Reset to "fresh iteration" state.
    void reset() noexcept
    {
        converged = false;
        stop_requested = false;
        reason.clear();
    }
};

} // namespace ATV
