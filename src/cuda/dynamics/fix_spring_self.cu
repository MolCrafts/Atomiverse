// Each tethered atom is pulled to its own anchor by a harmonic spring.
#include "atomiverse/core/internal/spring_self.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/dynamics/fix_spring_self.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>
#include <atomiverse/cuda/device/compat/thrust/sequence.h>

namespace ATV::cuda::md
{
namespace
{
__global__ void snapshot(Frame::Atoms a, int n, Box box, bool all, int type, internal::SpringOrigin* origins, int* rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    rows[i] = i;
    origins[i].tag = a.tag[i];
    origins[i].selected = all || a.type[i] == type;
    const auto r = cuda::internal::open_position(a, box.current(), i);
    origins[i].r[0] = r.x;
    origins[i].r[1] = r.y;
    origins[i].r[2] = r.z;
}

__device__ int lookup(std::int64_t tag, const std::int64_t* keys, const int* sorted, int count)
{
    if (!count)
        return -1;
    const auto* it = thrust::lower_bound(thrust::seq, keys, keys + count, tag);
    return it != keys + count && *it == tag ? sorted[it - keys] : -1;
}

// Sort the incoming tags only at run boundaries. A newly added atom has
// no spring. Every initially selected atom must still occur exactly once.
__global__ void match_tags(const std::int64_t* keys, const int* sorted, int n, const internal::SpringOrigin* origins,
                           int count, int* rows, int* invalid, const std::int64_t* original, const int* index)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && i && keys[i] == keys[i - 1])
        atomicOr(invalid, 1);
    if (i < count && origins[i].selected && lookup(origins[i].tag, keys, sorted, n) < 0)
        atomicOr(invalid, 2);
    if (i < n && rows)
        rows[sorted[i]] = lookup(keys[i], original, index, count);
}

__global__ void tether(Frame::Atoms a, int n, Box box, const internal::SpringOrigin* origins, const std::int64_t* keys,
                       const int* sorted, int count, int* rows, double k, int mask, bool forces, ForceFault* fault,
                       double* sum, acc_t* energy)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double u = 0;
    if (i < n)
    {
        int j = rows[i];
        // Tile ordering leaves rows intact. Cache a physical permutation.
        if (j < 0 || origins[j].tag != a.tag[i])
            rows[i] = j = lookup(a.tag[i], keys, sorted, count);
        if (j >= 0 && origins[j].selected)
        {
            const auto open = cuda::internal::open_position(a, box.current(), i);
            const double r[3] = {open.x, open.y, open.z};
            fixed_t* f[] = {a.fx, a.fy, a.fz};
            for (int d = 0; d < 3; ++d)
            {
                if (mask & (1 << d))
                {
                    double delta = r[d] - origins[j].r[d];
                    u += delta * delta;
                    if (forces)
                        add_force_owned(f[d], i, -k * delta, fault);
                }
            }
        }
    }
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage storage;
    double total = Reduce(storage).Sum(u);
    if (threadIdx.x == 0)
    {
        atomicAdd(sum, 0.5 * k * total);
        if (energy)
            atomicAdd(energy, 0.5 * k * total);
    }
}
} // namespace

FixSpringSelf::FixSpringSelf(double K, const std::string& direction, std::optional<int> type)
    : k_(K), type_(type), axes_(ATV::md::internal::spring_axes(K, direction))
{
}

void FixSpringSelf::build(const BuildContext& ctx)
{
    if (!sum_.empty())
        throw std::runtime_error("FixSpringSelf: use a separate spring per live driver");
    const auto& a = ctx.frame.atoms;
    if (type_ && !a.type)
        throw std::invalid_argument("FixSpringSelf: supply atoms.type_id for type selection");
    const int n = ctx.frame.n_local();
    origins_.resize(n);
    sum_.resize(1);
    try
    {
        invalidate_inputs(InputChange::Identity, ctx);
    }
    catch (...)
    {
        destroy({ctx.runtime, ctx.frame});
        throw;
    }
}

void FixSpringSelf::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (!has_input_change(changes, InputChange::Identity))
        return;
    const int n = ctx.frame.n_local();
    auto a = ctx.frame.atoms;
    if (ctx.frame.n_ghost() || (n && (!a.tag || !a.image)))
        throw std::invalid_argument("FixSpringSelf: provide a full Frame with tags and images");
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int count = static_cast<int>(origins_.size());
    const bool initial = epoch_ == 0;
    thrust::device_vector<std::int64_t> keys(n);
    thrust::device_vector<int> sorted(n);
    thrust::device_vector<int> rows(n, -1);
    thrust::device_vector<int> invalid(1);
    if (n)
    {
        if (initial)
        {
            snapshot<<<grid_size(n), kDefaultBlock, 0, stream>>>(a, n, ctx.runtime.host_box, !type_, type_.value_or(0),
                                                                 origins_.data().get(), rows.data().get());
        }
        else
        {
            thrust::sequence(rows.begin(), rows.end());
        }
        size_t bytes = 0;
        auto sort = [&](void* temp) {
            ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, a.tag, keys.data().get(), rows.data().get(),
                                                           sorted.data().get(), n, 0, 64, stream));
        };
        sort(nullptr);
        thrust::device_vector<unsigned char> scratch(bytes);
        sort(scratch.data().get());
    }
    if (n || count)
    {
        match_tags<<<grid_size(std::max(n, count)), kDefaultBlock, 0, stream>>>(
            keys.data().get(), sorted.data().get(), n, origins_.data().get(), count,
            initial ? nullptr : rows.data().get(), invalid.data().get(), keys_.data().get(), sorted_.data().get());
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    int error = invalid[0];
    if (error & 1)
        throw std::invalid_argument("FixSpringSelf: provide unique atom tags");
    if (error & 2)
        throw std::runtime_error("FixSpringSelf: missing tethered atom tag");
    if (initial)
    {
        keys_.swap(keys);
        sorted_.swap(sorted);
    }
    rows_.swap(rows);
    ++epoch_;
}

void FixSpringSelf::launch(const LaunchContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* sum = sum_.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(sum, 0, sizeof(double), stream));
    int n = ctx.frame.n_local();
    if (!n)
        return;
    tether<<<grid_size(n), kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, n, ctx.runtime.host_box, origins_.data().get(), keys_.data().get(), sorted_.data().get(),
        static_cast<int>(origins_.size()), rows_.data().get(), k_,
        static_cast<int>(axes_[0]) + 2 * static_cast<int>(axes_[1]) + 4 * static_cast<int>(axes_[2]),
        ctx.forces_requested, ctx.frame.force_fault, sum, ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void FixSpringSelf::on_retrieve(const BuildContext& /*ctx*/) { energy_ = sum_[0]; }
void FixSpringSelf::destroy(const DestroyContext& /*ctx*/)
{
    origins_ = decltype(origins_){};
    rows_ = decltype(rows_){};
    keys_ = decltype(keys_){};
    sorted_ = decltype(sorted_){};
    sum_ = decltype(sum_){};
    epoch_ = 0;
}
} // namespace ATV::cuda::md
