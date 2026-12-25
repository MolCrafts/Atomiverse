#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda {

/// @brief Stream-ordered state of one driver invocation. Initialize at setup.
/// A component can request a stop before criteria are polled. The owner
/// retains the component reason when reason_index is -1.
struct DeviceVerdict {
    struct Contribution {
        Verdict vote;
        bool required;
    };

    static constexpr int undeclared_convergence = -1;
    BigInt completed = 0;
    Verdict verdict = Verdict::Continue;
    int reason_index = -1;
    int error = 0;
    bool stop_requested = false;
    ConvergenceMetrics metrics{};

    /// @brief Fold criterion votes on the driver stream, freezing terminal state.
    /// @param state Device state, owned by the invocation.
    /// @param votes Device slots in registration order.
    /// @param count Number of slots.
    /// @param iteration Zero-based index of the completed iteration.
    /// @param stream Stream used by all producers.
    static void compose(DeviceVerdict* state, const Contribution* votes,
                        int count, BigInt iteration, cudaStream_t stream);
};

} // namespace ATV::cuda
