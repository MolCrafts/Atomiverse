/// @file cuda/minimize/internal/batch.cuh
/// @brief Private control and diagnostic storage for bounded minimizer submission.
#pragma once

#include "atomiverse/core/optimization_record.h"
#include "atomiverse/cuda/driver/internal/device_verdict.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <vector>

namespace ATV::cuda::minimizer
{
class ConvCheck;
namespace internal
{
void throw_line_failure(int failure, const Frame& frame);

// Internal opt-in for evaluators whose entire force phase honors opt.enabled.
struct PredicatedForce
{
};

struct State
{
    int enabled = 1;
    int failure = 0;
    bool internal_invalid = false, internal_exhausted = false;
    bool distance_failed = false;
    ForceFault fault;
    BigInt completed = 0;
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics metrics;
};

struct TraceBlock
{
    static constexpr BigInt capacity = 32;
    int size;
    ATV::minimizer::OptRecord records[capacity];
};

struct Batch
{
    State* device = nullptr;
    TraceBlock* block = nullptr;
    TraceBlock* pinned = nullptr;
    std::exception_ptr delivery_error;
    void prepare(bool retain_trace, cudaStream_t stream);
    // Only after stream completion, before submitting a fresh run.
    void restart()
    {
        terminal = false;
        delivery_error = nullptr;
    }
    BigInt next_chunk(BigInt remaining);
    void publish(cudaStream_t stream);
    Verdict* votes = nullptr;
    bool* requirements = nullptr;
    ConvCheck* check = nullptr;
    std::vector<ATV::minimizer::OptRecord>* trace = nullptr;
    ~Batch();

    // Host components can request a stop during launch. Retire each
    // submission before allowing another such side effect.
    bool single_step = false;

  private:
    int* enabled = nullptr; // pinned completion word, reused in stream order
    std::mutex mutex;
    std::condition_variable space;
    int outstanding = 0;
    bool terminal = false;
};
} // namespace internal
} // namespace ATV::cuda::minimizer
