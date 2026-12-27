#pragma once

#include "atomiverse/cuda/device/error.cuh"
#include <cmath>
#include <condition_variable>
#include <exception>
#include <mutex>

namespace ATV::cuda::scf::internal {
struct Excitation {
    int i, j, a, b;

    // Invert the strict lower triangle p = i*(i-1)/2 + j.
    __host__ __device__ static int row(int p) {
        return int((1 + sqrt(1. + 8. * p)) / 2);
    }
    __host__ __device__ static int pairs(int n) { return n * (n - 1) / 2; }
    __host__ __device__ static Excitation unpack(int k, int n, int na, int nb) {
        const int va = n - na, vb = n - nb;
        for (int spin = 0; spin < 2; ++spin) {
            int o = spin ? nb : na, v = spin ? vb : va, oi = spin ? na : 0,
                vi = spin ? va : 0;
            if (k < o * v)
                return {oi + k / v, -1, vi + k % v, -1};
            k -= o * v;
            if (k < pairs(o) * pairs(v)) {
                int x = k / pairs(v), y = k % pairs(v), i = row(x), a = row(y);
                return {oi + i, oi + x - pairs(i), vi + a, vi + y - pairs(a)};
            }
            k -= pairs(o) * pairs(v);
        }
        return {k / (nb * va * vb), na + k / (va * vb) % nb, k / vb % va,
                va + k % vb};
    }
};

// A single stream orders each pinned copy before its callback and the next
// copy. Only the callback reads the pinned storage during submission.
template <class Status>
class UccsdWindow {
    std::mutex mutex;
    std::condition_variable ready;
    int pending = 0;
    bool terminal = false;
    cudaStream_t stream;
    Status* host = nullptr;

  public:
    explicit UccsdWindow(cudaStream_t s) : stream(s) {
        ATV_CUDA_CHECK(cudaMallocHost(&host, sizeof(Status)));
    }
    ~UccsdWindow() {
        if (std::uncaught_exceptions())
            cudaStreamSynchronize(stream);
        cudaFreeHost(host);
    }
    bool next() {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return terminal || pending < 2; });
        return !terminal;
    }
    void publish(const Status* status) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(host, status, sizeof(Status),
                                       cudaMemcpyDeviceToHost, stream));
        {
            std::lock_guard lock(mutex);
            ++pending;
        }
        auto deliver = [](void* data) {
            auto& self = *static_cast<UccsdWindow*>(data);
            std::lock_guard lock(self.mutex);
            self.terminal |=
                self.host->iterations != 0 || self.host->failed != 0;
            --self.pending;
            self.ready.notify_one();
        };
#ifdef ATV_GPU_HIP
        ATV_CUDA_CHECK(hipLaunchHostFunc(stream, deliver, this));
#else
        ATV_CUDA_CHECK(cudaLaunchHostFunc(stream, deliver, this));
#endif
    }
};
} // namespace ATV::cuda::scf::internal
