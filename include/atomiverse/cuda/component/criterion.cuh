/// @file cuda/component/criterion.cuh
/// @brief CUDA termination criterion participating in Component lifecycle.
#pragma once
#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/component/component.cuh"
#include <stdexcept>
#include <string>
namespace ATV::cuda {
/// @brief Everything a handler is allowed to look at.
struct LoopState {
    BigInt iteration; ///< 0-based index of the iteration just completed.
    const cuda::Frame& frame; ///< Device-resident state as it now stands.
    const cuda::Context&
        runtime; ///< Execution context (streams, service slices).
    const ConvergenceMetrics&
        metrics; ///< What this loop's components measured.
                 ///< @see facade/loop.h
};

/// @brief A termination policy, asked once after every iteration of the loop it is on.
class Criterion : public Component {
  public:
    virtual ~Criterion() = default;

    /// @brief Whether this policy is required for successful convergence.
    /// @return False for stop-only guards; convergence criteria override this.
    virtual bool contributes_to_convergence() const { return false; }

    /// @brief Identifier, used in the stop reason the driver reports.
    /// @brief Verdict-only policies have no scheduled measurement.
    void launch(const LaunchContext&) override {}

    /// @brief Judge the iteration just completed.
    /// @param state Iteration index, frame, context, metrics.
    /// @return `Continue`, `Converged` or `Stop`. @see ATV::Verdict
    virtual Verdict verdict(const LoopState& state) = 0;

    // ── Device-decided loops (iron law 10) ─────────────────────────────
    //
    // A loop whose iterations the device repeats on its own (a CUDA graph
    // WHILE node, `cuda::Driver::run_device_loop_`) asks its criteria on the
    // device: each enqueues its verdict into a device word, the driver's
    // close kernel composes them with the same severity rule as
    // `poll_criteria_` and decides whether the next iteration runs. The
    // host reads nothing until the loop has ended.

    /// @brief Whether this policy can judge on the device.
    /// @return False by default: the policy only judges host metrics.
    virtual bool judges_on_device() const { return false; }

    /// @brief Enqueue, on `ctx.runtime.stream`, a kernel that writes this
    ///        policy's verdict of the iteration just completed into `*vote`
    ///        (`static_cast<int>(ATV::Verdict)`). Recorded once into the
    ///        loop graph and replayed every iteration: device work only.
    /// @param ctx Launch context of the loop body.
    /// @param vote Device word of this policy's vote.
    virtual void enqueue_verdict(const LaunchContext& ctx, int* vote) {
        (void)ctx;
        (void)vote;
        throw std::logic_error("criterion '" + name()
                               + "' cannot judge a device-decided loop");
    }

    /// @brief Enqueue the asynchronous copies `conclude` reads (pinned
    ///        memory), before the loop's single end-of-loop synchronization.
    /// @param ctx Execution context of the loop.
    virtual void enqueue_retrieve(const cuda::Context& ctx) { (void)ctx; }

    /// @brief Publish host results of the deciding iteration after the
    ///        loop's end-of-loop synchronization (metrics, result fields).
    /// @param state The last completed iteration, frame, context, metrics.
    virtual void conclude(const LoopState& state) { (void)state; }
};

} // namespace ATV::cuda
