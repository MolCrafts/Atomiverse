#pragma once

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cuda::md::internal {
struct PolarizationSample;

template <class Result>
inline constexpr bool supports_tilt =
    std::is_same_v<Result, PolarizationSample>;

using Moment = ::cuda::std::array<double, 3>;

template <class Result>
struct Record {
    Moment moment;
    Result sample;
    bool invalid_volume,
        triclinic; // Sticky until retrieval, even across graph replays.
};

using MomentReduce = cub::BlockReduce<Moment, kDefaultBlock>;
using MomentAdd = SumComponents<double, 3>;

template <class Result>
__global__ void prepare_moments(Box box, Record<Result>* result,
                                bool require_volume) {
    result->moment = {};
    const auto current = box.current();
    if (!supports_tilt<Result> && !current.ortho)
        result->triclinic = true;
    else if (require_volume && !(current.volume() > 0))
        result->invalid_volume = true;
}

template <class Result, class Apply>
__global__ void accumulate_moments(Frame::Atoms a, int n, Box box_arg,
                                   Record<Result>* record, Apply apply) {
    if (record->invalid_volume || record->triclinic)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Moment m{};
    if (i < n) {
        const double q = a.charge[i];
        if constexpr (!std::is_same_v<Apply, std::nullptr_t>)
            apply(a, i, q);
        const auto box = box_arg.current();
        const auto* image = a.image + 3 * i;
        Moment shift{};
        for (int d = 0; d < 3; ++d) {
            if (supports_tilt<Result> && !box.ortho) {
                for (int j = 0; j < 3; ++j)
                    shift[d] += box.cell[3 * d + j] * double(image[j]);
            } else {
                shift[d] = box.length(d) * double(image[d]);
            }
        }
        m[0] = q * (load_position(a.x, a.x_corr, i) + shift[0]);
        m[1] = q * (load_position(a.y, a.y_corr, i) + shift[1]);
        m[2] = q * (load_position(a.z, a.z_corr, i) + shift[2]);
    }
    __shared__ MomentReduce::TempStorage storage;
    const Moment sum = MomentReduce(storage).Reduce(m, MomentAdd{});
    if (threadIdx.x == 0)
        for (int d = 0; d < 3; ++d)
            atomicAdd(&record->moment[d], sum[d]);
}

template <class Result, class Finish>
__global__ void finalize_moments(Box box, Record<Result>* result,
                                 Finish finish) {
    if (!result->invalid_volume && !result->triclinic)
        finish(result->sample, result->moment, box.current().volume());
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
    if (!supports_tilt<Result> && !box.ortho)
        throw std::runtime_error(
            "Itinerant polarization requires an orthorhombic cell");
    if (require_volume)
        require_positive_volume(box.volume());
    if (!records_.contains(&ctx.runtime)) {
        Record<Result>* next = nullptr;
        ATV_CUDA_CHECK(device_malloc(&next, sizeof(*next)));
        std::unique_ptr<Record<Result>, FreeDevice> record(next);
        ATV_CUDA_CHECK(cudaMemset(next, 0, sizeof(*next)));
        records_.emplace(&ctx.runtime, std::move(record));
    }
}

template <class Result>
template <class Finish, class Apply>
const Record<Result>* Polarization<Result>::reduce(const LaunchContext& ctx,
                                                   Finish finish, Apply apply) {
    auto* device = records_.at(&ctx.runtime).get();
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int n = ctx.frame.n_local();
    const auto box = ctx.runtime.host_box;
    prepare_moments<<<1, 1, 0, stream>>>(box, device, finish.require_volume);
    accumulate_moments<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, n, box, device, apply);
    finalize_moments<<<1, 1, 0, stream>>>(box, device, finish);
    ATV_CUDA_CHECK(cudaGetLastError());
    return device;
}

template <class Result>
void Polarization<Result>::retrieve(const BuildContext& ctx) {
    auto* device = records_.at(&ctx.runtime).get();
    Record<Result> record;
    ATV_CUDA_CHECK(
        cudaMemcpy(&record, device, sizeof(record), cudaMemcpyDeviceToHost));
    if (record.invalid_volume || record.triclinic) {
        ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(record)));
        if (record.triclinic)
            throw std::runtime_error(
                "Itinerant polarization requires an orthorhombic cell");
        throw std::runtime_error(
            "Itinerant polarization requires positive cell volume");
    }
    host = record.sample;
}

template <class Result>
void Polarization<Result>::release(const DestroyContext& ctx) {
    if (auto record = records_.extract(&ctx.runtime); record)
        ATV_CUDA_CHECK(cudaFree(record.mapped().release()));
}
} // namespace ATV::cuda::md::internal
