/// @file cuda/minimize/internal/batch.cuh
/// @brief Private control and diagnostic storage for bounded minimizer submission.
#pragma once

#include "atomiverse/core/optimization_record.h"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <vector>

namespace ATV::cuda::minimizer {
class ConvCheck;
namespace internal {
void throw_line_failure(int failure, const Frame& frame);

// Internal opt-in for evaluators whose entire force phase honors opt.enabled.
struct PredicatedForce {};

struct State {
    static constexpr int capacity = 32;
    int enabled = 1;
    int failure = 0;
    ForceFault fault;
    BigInt completed = 0;
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics metrics;
    ATV::minimizer::OptRecord records[capacity];
};

struct Batch {
    State* device = nullptr;
    State* host = nullptr;
    Verdict* votes = nullptr;
    bool* requirements = nullptr;
    ConvCheck* check = nullptr;
    std::vector<ATV::minimizer::OptRecord>* trace = nullptr;
    ~Batch();
};
} // namespace internal
} // namespace ATV::cuda::minimizer
