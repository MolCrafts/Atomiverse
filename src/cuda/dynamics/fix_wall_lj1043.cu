/// @file cuda/dynamics/fix_wall_lj1043.cu
/// @brief Two-pass device evaluation of the planar Steele wall.
#include "atomiverse/cuda/dynamics/fix_wall_lj1043.cuh"

#include <bit>
#include <climits>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/steele.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md
{
namespace internal
{
struct SteeleRecord
{
    int candidate = INT_MAX;
    int first = -1;
    double coordinate = 0;
    acc_t energy = 0;
};
} // namespace internal
namespace
{
using internal::SteeleRecord;

__global__ void validate_wall(const pos_t* x, const pos_t* correction, int n, double plane, int side,
                              SteeleRecord* record)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        record->energy = 0;
    if (i < n && side * (plane - load_position(x, correction, i)) <= 0)
        atomicMin(&record->candidate, i);
}

__global__ void apply_wall(const pos_t* x, const pos_t* correction, int n, double plane, int side, double cutoff,
                           ATV::md::internal::Steele wall, fixed_t* force, ForceFault* fault, acc_t* energy,
                           SteeleRecord* record)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The stream boundary makes candidate uniform. Only lane zero touches
    // first, so later graph replays cannot overwrite the original contact.
    const int bad = record->candidate;
    if (bad != INT_MAX)
    {
        if (i == 0 && record->first < 0)
        {
            record->first = bad;
            record->coordinate = load_position(x, correction, bad);
        }
        return;
    }
    acc_t u = 0;
    if (i < n)
    {
        const double delta = side * (plane - load_position(x, correction, i));
        if (delta <= cutoff)
        {
            const auto point = wall.evaluate(delta, side, cutoff);
            if (force)
                add_force_owned(force, i, point.force, fault);
            u = point.energy;
        }
    }
    if (energy)
    {
        using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
        __shared__ Reduce::TempStorage storage;
        const acc_t sum = Reduce(storage).Sum(u);
        if (threadIdx.x == 0)
        {
            atomicAdd(energy, sum);
            atomicAdd(&record->energy, sum);
        }
    }
}
} // namespace

FixWallLJ1043::FixWallLJ1043(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff)
    : axis_(axis), side_(side), wall_pos_(wall_pos), epsilon_(epsilon), sigma_(sigma), cutoff_(cutoff)
{
    ATV::md::internal::validate_steele(axis, side, epsilon, sigma, cutoff);
    if (!std::isfinite(wall_pos))
        throw std::invalid_argument("FixWallLJ1043: wall_pos must be finite [Å]");
}

std::uint64_t FixWallLJ1043::graph_epoch() const
{
    std::uint64_t key = 2 * axis_ + static_cast<int>(side_ > 0);
    for (double v : {wall_pos_, epsilon_, sigma_, cutoff_})
        key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<std::uint64_t>(v);
    return key;
}

void FixWallLJ1043::build(const BuildContext& /*ctx*/)
{
    ATV_CUDA_CHECK(device_malloc(&record_, sizeof(SteeleRecord)));
    const SteeleRecord clean{};
    ATV_CUDA_CHECK(cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
}

void FixWallLJ1043::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto& a = frame.atoms;
    const int n = frame.n_local();
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* const x = axis_ == 0 ? a.x : axis_ == 1 ? a.y : a.z;
    auto* const correction = axis_ == 0 ? a.x_corr : axis_ == 1 ? a.y_corr : a.z_corr;
    auto* force = axis_ == 0 ? a.fx : axis_ == 1 ? a.fy : a.fz;
    validate_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(x, correction, n, wall_pos_, side_, record_);
    apply_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        x, correction, n, wall_pos_, side_, cutoff_, ATV::md::internal::Steele(epsilon_, sigma_, cutoff_),
        ctx.forces_requested ? force : nullptr, frame.force_fault,
        ctx.energy_requested ? &frame.scalars->energy : nullptr, record_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void FixWallLJ1043::on_retrieve(const BuildContext& /*ctx*/)
{
    SteeleRecord host{};
    ATV_CUDA_CHECK(cudaMemcpy(&host, record_, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.first >= 0)
    {
        const SteeleRecord clean{};
        ATV_CUDA_CHECK(cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
        ATV::md::internal::throw_steele_contact(host.first, axis_, side_, wall_pos_, host.coordinate);
    }
    last_u_ = host.energy;
}

void FixWallLJ1043::destroy(const DestroyContext& /*ctx*/)
{
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}
} // namespace ATV::cuda::md
