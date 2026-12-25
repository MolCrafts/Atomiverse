#pragma once

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include <memory>

namespace ATV::cuda::md::internal {
using Moment = ::cuda::std::array<double, 3>;
using MomentReduce = cub::BlockReduce<Moment, kDefaultBlock>;
using MomentAdd = SumComponents<double, 3>;

__global__ void accumulate_moments(Frame::Atoms, int, Box, Moment*);

template <class Result, class Finish>
__global__ void finalize_moments(const Moment* partials, int count, Box box,
                                 Result* result, Finish finish) {
    Moment m{};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        m = MomentAdd{}(m, partials[i]);
    __shared__ MomentReduce::TempStorage storage;
    const Moment mu = MomentReduce(storage).Reduce(m, MomentAdd{});
    if (threadIdx.x == 0)
        finish(*result, mu, box.current().volume());
}

// Copies retain the retrieved sample. Only build owns a fresh device workspace.
template <class Result>
class Polarization {
  public:
    Polarization() = default;
    Polarization(const Polarization& other) : host(other.host) {}
    Polarization& operator=(const Polarization& other) {
        if (this != &other) {
            release();
            host = other.host;
        }
        return *this;
    }
    Polarization(Polarization&&) noexcept = default;
    Polarization& operator=(Polarization&&) noexcept = default;

    void prepare(const BuildContext& ctx, bool require_volume) {
        const auto& box = ctx.runtime.host_box;
        if (!box.ortho)
            throw std::runtime_error(
                "Itinerant polarization requires an orthorhombic cell");
        if (require_volume)
            require_positive_volume(box);
        const int count = grid_size(ctx.frame.capacity());
        if (!partials_ || count > blocks_) {
            Moment* next = nullptr;
            ATV_CUDA_CHECK(device_malloc(&next, count * sizeof(Moment)));
            partials_.reset(next);
            blocks_ = count;
        }
        if (!device) {
            Result* next = nullptr;
            ATV_CUDA_CHECK(device_malloc(&next, sizeof(Result)));
            device.reset(next);
            ATV_CUDA_CHECK(cudaMemset(next, 0, sizeof(Result)));
        }
    }

    template <class Finish>
    void reduce(const LaunchContext& ctx, Finish finish) {
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        const int n = ctx.frame.n_local();
        const int count = grid_size(n);
        const auto box = ctx.runtime.host_box;
        accumulate_moments<<<count, kDefaultBlock, 0, stream>>>(
            ctx.frame.atoms, n, box, partials_.get());
        finalize_moments<<<1, kDefaultBlock, 0, stream>>>(
            partials_.get(), count, box, device.get(), finish);
        ATV_CUDA_CHECK(cudaGetLastError());
    }

    void retrieve() {
        ATV_CUDA_CHECK(cudaMemcpy(&host, device.get(), sizeof(host),
                                  cudaMemcpyDeviceToHost));
    }

    void release() {
        ATV_CUDA_CHECK(cudaFree(partials_.release()));
        ATV_CUDA_CHECK(cudaFree(device.release()));
        blocks_ = 0;
    }

    static void require_positive_volume(const Box& box) {
        if (!(box.volume() > 0))
            throw std::runtime_error(
                "Itinerant polarization requires positive cell volume");
    }

    Result host{};
    std::unique_ptr<Result, decltype(&cudaFree)> device{nullptr, cudaFree};

  private:
    std::unique_ptr<Moment, decltype(&cudaFree)> partials_{nullptr, cudaFree};
    int blocks_ = 0;
};
} // namespace ATV::cuda::md::internal
