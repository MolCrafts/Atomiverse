#pragma once

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <stdexcept>

namespace ATV::cuda::md::internal {
template <class Result>
struct Record {
    Result sample;
    bool invalid_volume; // Sticky until retrieval, even across graph replays.
};

using Moment = ::cuda::std::array<double, 3>;
using MomentReduce = cub::BlockReduce<Moment, kDefaultBlock>;
using MomentAdd = SumComponents<double, 3>;

__global__ void accumulate_moments(Frame::Atoms, int, Box, Moment*);

template <class Result, class Finish>
__global__ void finalize_moments(const Moment* partials, int count, Box box,
                                 Record<Result>* result, Finish finish) {
    Moment m{};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        m = MomentAdd{}(m, partials[i]);
    __shared__ MomentReduce::TempStorage storage;
    const Moment mu = MomentReduce(storage).Reduce(m, MomentAdd{});
    if (threadIdx.x == 0 && !result->invalid_volume) {
        const double volume = box.current().volume();
        if (finish.require_volume && !(volume > 0))
            result->invalid_volume = true;
        else
            finish(result->sample, mu, volume);
    }
}

inline void require_positive_volume(double volume) {
    if (!(volume > 0))
        throw std::runtime_error(
            "Itinerant polarization requires positive cell volume");
}

template <class Result>
void Polarization<Result>::prepare(const BuildContext& ctx,
                                   bool require_volume) {
    const auto& box = ctx.runtime.host_box;
    if (!box.ortho)
        throw std::runtime_error(
            "Itinerant polarization requires an orthorhombic cell");
    if (require_volume)
        require_positive_volume(box.volume());
    const int count = grid_size(ctx.frame.capacity());
    if (!partials_ || count > blocks_) {
        Moment* next = nullptr;
        ATV_CUDA_CHECK(device_malloc(&next, count * sizeof(Moment)));
        partials_.reset(next);
        blocks_ = count;
    }
    if (!device_) {
        Record<Result>* next = nullptr;
        ATV_CUDA_CHECK(device_malloc(&next, sizeof(*next)));
        device_.reset(next);
        ATV_CUDA_CHECK(cudaMemset(next, 0, sizeof(*next)));
    }
}

template <class Result>
template <class Finish>
const Record<Result>* Polarization<Result>::reduce(const LaunchContext& ctx,
                                                   Finish finish) {
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int n = ctx.frame.n_local();
    const int count = grid_size(n);
    const auto box = ctx.runtime.host_box;
    auto* partials = static_cast<Moment*>(partials_.get());
    accumulate_moments<<<count, kDefaultBlock, 0, stream>>>(ctx.frame.atoms, n,
                                                            box, partials);
    finalize_moments<<<1, kDefaultBlock, 0, stream>>>(partials, count, box,
                                                      device_.get(), finish);
    ATV_CUDA_CHECK(cudaGetLastError());
    return device_.get();
}

template <class Result>
void Polarization<Result>::retrieve() {
    Record<Result> record;
    ATV_CUDA_CHECK(cudaMemcpy(&record, device_.get(), sizeof(record),
                              cudaMemcpyDeviceToHost));
    if (record.invalid_volume) {
        ATV_CUDA_CHECK(cudaMemset(device_.get(), 0, sizeof(record)));
        throw std::runtime_error(
            "Itinerant polarization requires positive cell volume");
    }
    host = record.sample;
}

template <class Result>
void Polarization<Result>::release() {
    ATV_CUDA_CHECK(cudaFree(partials_.release()));
    ATV_CUDA_CHECK(cudaFree(device_.release()));
    blocks_ = 0;
}
} // namespace ATV::cuda::md::internal
