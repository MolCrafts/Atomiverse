#pragma once
#include "atomiverse/cuda/driver/device_verdict.cuh"

namespace ATV::cuda::gpw::internal {

// Device state of one SCF. The density gate precedes criterion composition:
// another requirement can prolong a run without changing its accepted P.
struct ScfControl {
    DeviceVerdict status;
    double previous;
    double residual[2];
    bool retain, reset;
    __device__ bool updating() const {
        return status.verdict == Verdict::Continue && !status.error && !retain;
    }
};

struct History {
    int count, start, latest;
    bool valid;
};

} // namespace ATV::cuda::gpw::internal
