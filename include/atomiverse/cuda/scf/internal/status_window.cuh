/// @file cuda/scf/internal/status_window.cuh
/// @brief Bounded submission of device-controlled iterations.
#pragma once

#include "atomiverse/cuda/device/error.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <chrono>
#include <condition_variable>
#include <mutex>

namespace ATV::cuda::scf::internal {

/// @brief Keep at most two unread status copies in flight on one stream.
///
/// The host never synchronizes the stream: each `publish` enqueues an
/// asynchronous copy into pinned memory and a host callback, and `next`
/// sleeps only while two copies are unread. The device decides when a solve
/// ends, so an iteration submitted after that must leave the accepted result
/// alone.
///
/// @tparam Status Device record. `ended()` is true once the device accepted or
///         failed the solve, and stays true.
template <class Status>
class StatusWindow {
  public:
    explicit StatusWindow(cudaStream_t stream) : stream_(stream) {
        ATV_CUDA_CHECK(cudaMallocHost(&host_, sizeof(Status)));
        *host_ = {};
    }
    StatusWindow(const StatusWindow&) = delete;
    StatusWindow& operator=(const StatusWindow&) = delete;
    ~StatusWindow() {
        // Only an exception can leave copies in flight here.
        if (pending_)
            cudaStreamSynchronize(stream_);
        cudaFreeHost(host_);
    }

    /// @brief Open the window for another solve. Call after `finish`.
    void reopen() {
        *host_ = {};
        terminal_ = false;
    }

    /// @brief Wait for room for one more copy.
    /// @return False once a copy showed the end of the solve.
    bool next() { return !wait_(1); }

    /// @brief Enqueue a copy of the device record behind the submitted work.
    void publish(const Status* status) {
        {
            std::lock_guard lock(mutex_);
            ++pending_;
        }
        // The stream orders this copy before its callback and the next copy,
        // so one pinned record is enough.
        ATV_CUDA_CHECK(cudaMemcpyAsync(host_, status, sizeof(Status),
                                       cudaMemcpyDeviceToHost, stream_));
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchHostFunc(stream_, deliver_, this));
#else
        ATV_CUDA_CHECK(cudaLaunchHostFunc(stream_, deliver_, this));
#endif
    }

    /// @brief Wait for every enqueued copy.
    /// @return The last published record.
    const Status& finish() {
        wait_(0);
        return *host_;
    }

  private:
    static void deliver_(void* data) {
        auto& self = *static_cast<StatusWindow*>(data);
        std::lock_guard lock(self.mutex_);
        self.terminal_ |= self.host_->ended();
        --self.pending_;
        self.ready_.notify_one();
    }

    /// Wait until at most `unread` copies are in flight; true once terminal.
    bool wait_(int unread) {
        std::unique_lock lock(mutex_);
        // A failed stream skips its callbacks. Query it only when a copy is
        // late, to report that error instead of waiting forever.
        while (!ready_.wait_for(lock, std::chrono::seconds(1),
                                [&] { return pending_ <= unread; })) {
#ifdef ATV_GPU_HIP
            const auto status = hipStreamQuery(stream_);
#else
            const auto status = cudaStreamQuery(stream_);
#endif
            if (status != cudaErrorNotReady)
                ATV_CUDA_CHECK(status);
        }
        return terminal_;
    }

    cudaStream_t stream_;
    Status* host_ = nullptr;
    std::mutex mutex_;
    std::condition_variable ready_;
    int pending_ = 0;
    bool terminal_ = false;
};

} // namespace ATV::cuda::scf::internal
