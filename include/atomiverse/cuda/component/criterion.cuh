/// @file cuda/component/criterion.cuh
/// @brief CUDA termination criterion participating in Component lifecycle.
#pragma once
#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/component/component.cuh"
#include <stdexcept>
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

/// @brief Device pointers remain valid for the active loop.
struct JudgeContext {
    const cuda::Context& runtime;
    const cuda::Frame& frame;
    const long long* iteration;
    const ConvergenceMetrics* metrics;
    int* verdict;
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
    virtual Verdict verdict(const LoopState&) {
        throw std::logic_error(name() + " is judged on the device");
    }
    /// @brief Whether this criterion enqueues its judgment on the loop stream.
    virtual bool judged_on_device() const { return false; }
    /// @brief Enqueue a graph-capturable verdict for this iteration.
    /// @param ctx Device iteration, metrics and destination slot.
    virtual void judge(const JudgeContext&) {
        throw std::logic_error(name() + " is judged on the host");
    }
};

} // namespace ATV::cuda
