/// @file cuda/driver/device_loop.cuh
/// @brief cuda::DeviceLoop -- the device-side iteration control of a
///        `cuda::Driver` whose loop the device decides (iron law 10).
///
/// One iteration of the driver's plan, followed by every criterion's device
/// verdict and a close kernel, is captured once into the body of a CUDA graph
/// WHILE node. The close kernel composes the verdicts with the severity rule
/// of `Driver::poll_criteria_` (Stop > Converged > Continue; every declared
/// convergence requirement must pass; a stop-only guard may not converge),
/// counts the iteration and sets the WHILE condition to "Continue and budget
/// left". The host launches the graph once per solve and reads the control
/// word once at the end: no host wait, copy or branch per iteration.
///
/// The graph bakes the plan's device pointers. It is captured again when the
/// caller's key changes (stream, frame, plan components and their graph
/// epochs, criteria), which happens only at build-time boundaries.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace ATV {
namespace cuda {

/// @brief Control word of one device-decided loop (device memory).
struct LoopControl {
    int verdict = 0;    ///< Reduced `ATV::Verdict` of the last iteration.
    int iterations = 0; ///< Completed iterations [count].
    int budget = 0;     ///< Iteration cap of this solve [count].
    int stop = -1;      ///< First criterion that voted Stop, -1 if none.
    int converged = -1; ///< First convergence criterion that passed.
    int invalid = -1;   ///< A stop-only guard that voted Converged.
};

/// @brief Owner of a device loop's control word, vote words and graph.
class DeviceLoop {
  public:
    DeviceLoop() = default;
    DeviceLoop(const DeviceLoop&) = delete;
    DeviceLoop& operator=(const DeviceLoop&) = delete;
    DeviceLoop(DeviceLoop&& o) noexcept;
    DeviceLoop& operator=(DeviceLoop&& o) noexcept;
    ~DeviceLoop();

    /// @brief Run the loop: capture its graph when @p key changed, reset the
    ///        control word and launch the graph. Device work only.
    /// @param stream Stream of the loop (the parent's compute stream).
    /// @param key Everything the captured body bakes in.
    /// @param budget Iteration cap [count, >= 1].
    /// @param contributes Per criterion: required for convergence.
    /// @param body Records one iteration (plan phases, then one
    ///        `enqueue_verdict` per criterion into `votes()[k]`) on
    ///        @p stream while it captures.
    void launch(cudaStream_t stream, const std::vector<std::uintptr_t>& key,
                int budget, const std::vector<bool>& contributes,
                const std::function<void()>& body);

    /// @brief Device vote words, one per criterion (valid inside `body`).
    int* votes() const noexcept { return votes_; }

    /// @brief Enqueue the copy of the control word into pinned memory; the
    ///        caller's one end-of-loop synchronization makes it readable.
    void enqueue_retrieve(cudaStream_t stream);

    /// @brief The control word copied by the last `enqueue_retrieve`
    ///        (after the caller synchronized).
    const LoopControl& control() const noexcept { return *host_; }

    /// @brief Free the graph and the device words.
    void reset() noexcept;

  private:
    void release_graph_() noexcept;
    LoopControl* control_ = nullptr; ///< Device.
    LoopControl* host_ = nullptr;    ///< Pinned mirror.
    int* votes_ = nullptr;           ///< Device, `votes_capacity_` words.
    int votes_capacity_ = 0;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    std::vector<std::uintptr_t> key_;
};

} // namespace cuda
} // namespace ATV
