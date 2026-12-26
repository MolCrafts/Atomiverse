/// @file cuda/driver/internal/device_verdict.cuh
/// @brief Ordered criterion composition for one iteration, independent of the loop.
#pragma once

#include <cstddef>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda::driver::internal {

/// One thread folds the policies in registration order. A component stop
/// already has a reason, so no criterion may replace it. Continue is neutral
/// only for guards. Even after Stop, a guard claiming success is an error.
struct DeviceVerdict {
    static constexpr std::size_t none = static_cast<std::size_t>(-1);
    std::size_t reason = none;
    bool stopped = false;
    bool unsatisfied = false;
    bool invalid = false;

    __host__ __device__ void add(std::size_t index, Verdict vote,
                                 bool required) {
        if (vote == Verdict::Stop && !stopped) {
            stopped = true;
            reason = index;
        }
        if (required) {
            unsatisfied |= vote != Verdict::Converged;
            if (!stopped && reason == none)
                reason = index;
        } else if (vote == Verdict::Converged) {
            invalid = true;
        }
    }

    __host__ __device__ Verdict result() const {
        if (stopped || invalid)
            return Verdict::Stop;
        return reason != none && !unsatisfied ? Verdict::Converged
                                              : Verdict::Continue;
    }
};

} // namespace ATV::cuda::driver::internal
