#pragma once

#include "atomiverse/cuda/device/error.cuh"
#include "scf_control.cuh"
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <mutex>

namespace ATV::cuda::gpw::internal {

struct ScfTrace {
    double energy, change, alpha, beta;

    void print(BigInt i) const {
        std::fprintf(stderr,
                     "[cuda gpw scf %3" PRId64
                     "] E=%.10f  dE=%.3e  err_a=%.3e err_b=%.3e\n",
                     i, energy, change, alpha, beta);
    }
};

// Single producer, single stream. A slot belongs to the stream until its
// callback publishes it, then to the producer until it has drained the trace.
class ScfWindow {
  public:
    static constexpr int chunk = 4;
    static constexpr int capacity = 2;

    explicit ScfWindow(cudaStream_t stream) : stream_(stream) {
        ATV_CUDA_CHECK(cudaMallocHost(&slots_, capacity * sizeof(Slot)));
    }
    ScfWindow(const ScfWindow&) = delete;
    ScfWindow& operator=(const ScfWindow&) = delete;
    ~ScfWindow() {
        // Normal retrieval drains all callbacks. An enqueue can also throw
        // between a copy and its callback, before submitted_ advances.
        if (pending_)
            cudaStreamSynchronize(stream_);
        cudaFreeHost(slots_);
    }

    bool acquire() {
        std::unique_lock lock(mutex_);
        while (submitted_ - published_ == capacity) {
            // A failed stream can skip callbacks. Probe only for asynchronous
            // errors on a stalled window, never to decide convergence.
            if (ready_.wait_for(lock, std::chrono::seconds(1))
                == std::cv_status::timeout) {
                lock.unlock();
#ifdef ATV_GPU_HIP
                auto status = hipStreamQuery(stream_);
#else
                auto status = cudaStreamQuery(stream_);
#endif
                if (status != cudaErrorNotReady)
                    ATV_CUDA_CHECK(status);
                lock.lock();
            }
        }
        const int end = published_;
        lock.unlock();
        drain(end);
        return !terminal_;
    }

    void submit(const ScfControl* state, const ScfTrace* trace) {
        Slot& slot = slots_[submitted_ % capacity];
        pending_ = true;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&slot.enabled, &state->enabled,
                                       sizeof(int), cudaMemcpyDeviceToHost,
                                       stream_));
        slot.count = 0;
        if (trace) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(&slot.count, &state->trace_count,
                                           sizeof(slot.count),
                                           cudaMemcpyDeviceToHost, stream_));
            ATV_CUDA_CHECK(cudaMemcpyAsync(slot.rows, trace, sizeof(slot.rows),
                                           cudaMemcpyDeviceToHost, stream_));
        }
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchHostFunc(stream_, publish, this));
#else
        ATV_CUDA_CHECK(cudaLaunchHostFunc(stream_, publish, this));
#endif
        ++submitted_;
    }

    // Called after final result retrieval has completed on the same stream.
    void finish() {
        pending_ = false;
        drain(submitted_);
    }

  private:
    struct Slot {
        int enabled;
        BigInt count;
        ScfTrace rows[chunk];
    };

    static void publish(void* data) {
        auto& window = *static_cast<ScfWindow*>(data);
        std::lock_guard lock(window.mutex_);
        ++window.published_;
        window.ready_.notify_one();
    }

    void drain(int end) {
        while (consumed_ < end) {
            const auto& slot = slots_[consumed_++ % capacity];
            terminal_ |= !slot.enabled;
            while (printed_ < slot.count) {
                slot.rows[printed_ % chunk].print(printed_);
                ++printed_;
            }
        }
    }

    cudaStream_t stream_;
    Slot* slots_ = nullptr;
    std::mutex mutex_;
    std::condition_variable ready_;
    int submitted_ = 0, published_ = 0, consumed_ = 0;
    BigInt printed_ = 0;
    bool pending_ = false, terminal_ = false;
};

} // namespace ATV::cuda::gpw::internal
