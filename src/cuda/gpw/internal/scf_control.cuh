#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"

namespace ATV::cuda::gpw::internal
{

// Device state of one SCF. The density gate precedes criterion composition:
// another requirement can prolong a run without changing its accepted P.
struct ScfControl
{
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics metrics{};
    int enabled = 1;
    int error = 0;
    BigInt completed = 0;
    double previous = 0;
    BigInt trace_count = 0;
    bool retain = false, reset = false;
    __device__ bool updating() const { return (enabled != 0) && (error == 0) && !retain; }
};

struct History
{
    int count, start, latest;
    bool valid;
};

} // namespace ATV::cuda::gpw::internal
