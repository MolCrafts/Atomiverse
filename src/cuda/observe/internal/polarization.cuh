#pragma once

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <stdexcept>

namespace ATV::cuda::md::internal {
using Moment = ::cuda::std::array<double, 3>;

template <class Result>
struct Record {
    Moment moment;
    Result sample;
    bool invalid_volume; // Sticky until retrieval, even across graph replays.
};

using MomentReduce = cub::BlockReduce<Moment, kDefaultBlock>;
using MomentAdd = SumComponents<double, 3>;

__global__ void accumulate_moments(Frame::Atoms, int, Box, Moment*);

template <class Result, class Finish>
__global__ void finalize_moments(Box box, Record<Result>* result,
                                 Finish finish) {
    // The next sample starts at zero, including on graph replay.
    const Moment mu = result->moment;
    result->moment = {};
    if (result->invalid_volume)
        return;
    const double volume = box.current().volume();
    if (finish.require_volume && !(volume > 0))
        result->invalid_volume = true;
    else
        finish(result->sample, mu, volume);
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
    const auto box = ctx.runtime.host_box;
    accumulate_moments<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, n, box, &device_->moment);
    finalize_moments<<<1, 1, 0, stream>>>(box, device_.get(), finish);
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
    ATV_CUDA_CHECK(cudaFree(device_.release()));
}
} // namespace ATV::cuda::md::internal
