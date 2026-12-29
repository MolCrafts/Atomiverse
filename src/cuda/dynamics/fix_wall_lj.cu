#include "atomiverse/cuda/dynamics/fix_wall_lj.cuh"

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <climits>

namespace ATV::cuda::md
{
namespace internal
{
struct WallRecord
{
    int candidate = INT_MAX;
    int first = -1;
    double coordinate = 0;
    acc_t reaction = 0;
};
} // namespace internal
namespace
{
using internal::WallRecord;

__global__ void validate_wall(const pos_t* x, const pos_t* correction, int n, double plane, int side,
                              WallRecord* record)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        record->reaction = 0;
    if (i < n && !(side * (plane - load_position(x, correction, i)) > 0))
        atomicMin(&record->candidate, i);
}

template <int P>
__global__ void apply_wall(const pos_t* x, const pos_t* correction, int n, ATV::md::internal::WallLJ<P> wall,
                           fixed_t* force, ForceFault* fault, acc_t* energy, acc_t* virial, WallRecord* record)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The validation pass is complete across the grid. Keep the first
    // failed launch's row and coordinate even if a replay moves that atom.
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
    using Totals = ::cuda::std::array<acc_t, 3>;
    Totals local{};
    if (i < n)
    {
        const double d = wall.side * (wall.plane - load_position(x, correction, i));
        if (d < wall.cutoff)
        {
            const auto point = wall.evaluate(d);
            local[0] = wall.side * point.normal_force;
            if (force)
                add_force_owned(force, i, -local[0], fault);
            if (energy)
                local[1] = point.energy;
            if (virial)
                local[2] = d * point.normal_force;
        }
    }
    using Reduce = cub::BlockReduce<Totals, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage storage;
    const auto sum = Reduce(storage).Reduce(local, SumComponents<acc_t, 3>{});
    if (threadIdx.x == 0)
    {
        atomicAdd(&record->reaction, sum[0]);
        if (energy)
            atomicAdd(energy, sum[1]);
        if (virial)
            atomicAdd(virial, sum[2]);
    }
}
} // namespace

template <int P>
void FixWallLJ<P>::build(const BuildContext& /*ctx*/)
{
    ATV_CUDA_CHECK(device_malloc(&record_, sizeof(WallRecord)));
    const WallRecord clean{};
    ATV_CUDA_CHECK(cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
}

template <int P>
void FixWallLJ<P>::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const auto& a = frame.atoms;
    const int axis = wall_.axis;
    const int n = frame.n_local();
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const pos_t* positions[] = {a.x, a.y, a.z};
    const pos_t* corrections[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* forces[] = {a.fx, a.fy, a.fz};
    validate_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(positions[axis], corrections[axis], n, wall_.plane,
                                                              wall_.side, record_);
    apply_wall<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        positions[axis], corrections[axis], n, wall_, ctx.forces_requested ? forces[axis] : nullptr, frame.force_fault,
        ctx.energy_requested ? &frame.scalars->energy : nullptr,
        ctx.stress_requested ? &frame.scalars->stress[axis] : nullptr, record_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

template <int P>
void FixWallLJ<P>::on_retrieve(const BuildContext& /*ctx*/)
{
    WallRecord host{};
    ATV_CUDA_CHECK(cudaMemcpy(&host, record_, sizeof(host), cudaMemcpyDeviceToHost));
    if (host.first >= 0)
    {
        const WallRecord clean{};
        ATV_CUDA_CHECK(cudaMemcpy(record_, &clean, sizeof(clean), cudaMemcpyHostToDevice));
        wall_.throw_contact(host.first, host.coordinate);
    }
    reaction_ = host.reaction;
}

template <int P>
void FixWallLJ<P>::destroy(const DestroyContext& /*ctx*/)
{
    ATV_CUDA_CHECK(cudaFree(record_));
    record_ = nullptr;
}

template class FixWallLJ<9>;
template class FixWallLJ<12>;
} // namespace ATV::cuda::md
