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
    bool internal_invalid = false;
    bool search_exhausted = false; ///< The line search found no lower energy.
    bool forces_current = false;   ///< The Frame holds the forces of the accepted trial.
    bool distance_failed = false;
    ForceFault fault;
    BigInt completed = 0;
    driver::internal::DeviceVerdict decision;
    ConvergenceMetrics metrics;
};

struct TraceBlock
{
    static constexpr BigInt capacity = 32;
    int size = 0;
    ATV::minimizer::OptRecord records[capacity];
};

/// @brief Chunks the stream has not finished. The submitting thread waits
///        here and the host callback of the stream reports here.
class Submissions
{
  public:
    /// @brief Forget the end of the last run. The stream must be idle.
    void restart() { terminal_ = false; }
    /// @brief Wait until fewer than `limit` chunks are unfinished.
    /// @param limit Chunks that may be in flight.
    /// @return False once a chunk reported the end of the run.
    [[nodiscard]] bool wait_below(int limit)
    {
        std::unique_lock lock(mutex_);
        space_.wait(lock, [this, limit] { return terminal_ || outstanding_ < limit; });
        return !terminal_;
    }
    /// @brief Count a chunk that is about to be submitted.
    void add()
    {
        std::scoped_lock lock(mutex_);
        ++outstanding_;
    }
    /// @brief Take back a chunk that has finished or was never submitted.
    /// @param terminal Whether the run ended in it.
    void retire(bool terminal)
    {
        {
            std::scoped_lock lock(mutex_);
            terminal_ |= terminal;
            --outstanding_;
        }
        space_.notify_one();
    }

  private:
    std::mutex mutex_;
    std::condition_variable space_;
    int outstanding_ = 0;
    bool terminal_ = false;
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
        submissions.restart();
        delivery_error = nullptr;
    }
    BigInt next_chunk(BigInt remaining);
    void publish(cudaStream_t stream);
    Verdict* votes = nullptr;
    bool* requirements = nullptr;
    ConvCheck* check = nullptr;
    std::vector<ATV::minimizer::OptRecord>* trace = nullptr;
    const char* exhausted_reason = ""; ///< Stop reason when `search_exhausted`.
    Batch() = default;
    ~Batch();
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    // Host components can request a stop during launch. Retire each
    // submission before allowing another such side effect.
    bool single_step = false;
    int* enabled = nullptr; // pinned completion word, reused in stream order
    Submissions submissions;
};
} // namespace internal
} // namespace ATV::cuda::minimizer
