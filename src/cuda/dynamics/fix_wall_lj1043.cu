/// @file cuda/dynamics/fix_wall_lj1043.cu
/// @brief Two-pass device evaluation of the planar Steele wall.
#include "atomiverse/cuda/dynamics/fix_wall_lj1043.cuh"

#include <bit>
#include <climits>

#include "atomiverse/core/steele.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md {
namespace internal {
struct SteeleRecord {
    int candidate = INT_MAX;
    int first = -1;
    double coordinate = 0;
    acc_t energy = 0;
};
} // namespace internal
namespace {
using internal::SteeleRecord;

__global__ void validate_wall(const pos_t* x, const pos_t* correction, int n,
                              double plane, int side, SteeleRecord* record) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        record->energy = 0;
    if (i < n && side * (plane - load_position(x, correction, i)) <= 0)
        atomicMin(&record->candidate, i);
}

__global__ void apply_wall(const pos_t* x, const pos_t* correction, int n,
                           double plane, int side, double cutoff,
                           ATV::md::internal::Steele wall, fixed_t* force,
                           ForceFault* fault, acc_t* energy,
                           SteeleRecord* record) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The stream boundary makes candidate uniform. Only lane zero touches
    // first, so later graph replays cannot overwrite the original contact.
    const int bad = record->candidate;
    if (bad != INT_MAX) {
        if (i == 0 && record->first < 0) {
            record->first = bad;
            record->coordinate = load_position(x, correction, bad);
        }
        return;
    }
    acc_t u = 0;
    if (i < n) {
        const double delta = side * (plane - load_position(x, correction, i));
        if (delta <= cutoff) {
            const auto point = wall.evaluate(delta, side, cutoff);
            if (force)
                add_force_owned(force, i, point.force, fault);
            u = point.energy;
        }
    }
    if (energy) {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage storage;
        const acc_t sum = Reduce(storage).Sum(u);
        if (threadIdx.x == 0) {
            atomicAdd(energy, sum);
            atomicAdd(&record->energy, sum);
        }
    }
}
} // namespace

FixWallLJ1043::FixWallLJ1043(int axis_, int side_, double wall_pos_,
                             double epsilon_, double sigma_, double cutoff_)
    : axis(axis_), side(side_), wall_pos(wall_pos_), epsilon(epsilon_),
      sigma(sigma_), cutoff(cutoff_) {
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
}

std::uint64_t FixWallLJ1043::graph_epoch() const {
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
    std::uint64_t key = 2 * axis + (side > 0);
    for (double v : {wall_pos, epsilon, sigma, cutoff})
        key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<std::uint64_t>(v);
    return key;
}

void FixWallLJ1043::build(const BuildContext&) {
    ATV_CUDA_CHECK(device_malloc(&record_, sizeof(SteeleRecord)));
    const SteeleRecord clean{};
    ATV_CUDA_CHECK(
        cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
}

void FixWallLJ1043::launch(const LaunchContext& ctx) {
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
    auto& frame = ctx.frame;
    const auto& a = frame.atoms;
    const int n = frame.n_local();
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto x = axis == 0 ? a.x : axis == 1 ? a.y : a.z;
    const auto correction = axis == 0   ? a.x_corr
                            : axis == 1 ? a.y_corr
                                        : a.z_corr;
    auto force = axis == 0 ? a.fx : axis == 1 ? a.fy : a.fz;
    validate_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        x, correction, n, wall_pos, side, record_);
    apply_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        x, correction, n, wall_pos, side, cutoff,
        ATV::md::internal::Steele(epsilon, sigma, cutoff),
        ctx.forces_requested ? force : nullptr, frame.force_fault,
        ctx.energy_requested ? &frame.scalars->energy : nullptr, record_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void FixWallLJ1043::on_retrieve(const BuildContext&) {
    SteeleRecord host{};
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, record_, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.first >= 0) {
        const SteeleRecord clean{};
        ATV_CUDA_CHECK(
            cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
        ATV::md::internal::throw_steele_contact(host.first, axis, side,
                                                wall_pos, host.coordinate);
    }
    last_u_ = host.energy;
}

void FixWallLJ1043::destroy(const DestroyContext&) {
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}
} // namespace ATV::cuda::md
