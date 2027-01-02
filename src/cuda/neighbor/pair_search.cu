/// @file cuda/neighbor/pair_search.cu
/// @brief Hierarchical cluster AABB search with exact CSR count and fill.

#include "cluster_bounds.cuh"
#include "nlist_impl.cuh"
#include "triclinic.cuh"

#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::md::nlist
{

// Coarse AABBs over 32 blocks reject most candidates, followed by warp-parallel
// block AABB rejection. A centroid grid with an atom-cutoff stencil is not
// conservative: a cluster can extend outside its center's cell by arbitrarily
// many bins.

namespace
{
__global__ void large_cluster_bounds_k(ClusterBounds b, int num_clusters, force_t* __restrict__ large_bounds,
                                       bool nearest, Box box_arg ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    int lane = threadIdx.x % kClusterSize;
    int group = (blockIdx.x * blockDim.x + threadIdx.x) / kClusterSize;
    int num_groups = (num_clusters + (kClusterSize - 1)) / kClusterSize;
    if (group >= num_groups)
        return;
    int ci = group * kClusterSize + lane;
    force_t lo_x = ci < num_clusters ? b.min_x[ci] : static_cast<force_t>(INFINITY);
    force_t lo_y = ci < num_clusters ? b.min_y[ci] : static_cast<force_t>(INFINITY);
    force_t lo_z = ci < num_clusters ? b.min_z[ci] : static_cast<force_t>(INFINITY);
    force_t hi_x = ci < num_clusters ? b.max_x[ci] : static_cast<force_t>(-INFINITY);
    force_t hi_y = ci < num_clusters ? b.max_y[ci] : static_cast<force_t>(-INFINITY);
    force_t hi_z = ci < num_clusters ? b.max_z[ci] : static_cast<force_t>(-INFINITY);
    if (nearest)
    {
        const auto box = box_arg.current().as<force_t>();
        const force_t half = 0.5;
        const force_t center[3] = {half * (lo_x + hi_x), half * (lo_y + hi_y), half * (lo_z + hi_z)};
        const force_t from[3] = {center[0] - warp::shuffle(center[0], 0), center[1] - warp::shuffle(center[1], 0),
                                 center[2] - warp::shuffle(center[2], 0)};
        // A cluster without atoms has an inverted box and stays out.
        if (ci < num_clusters && lo_x <= hi_x)
        {
            force_t to[3] = {from[0], from[1], from[2]};
            box.min_image(to[0], to[1], to[2]);
            const force_t shift[3] = {to[0] - from[0], to[1] - from[1], to[2] - from[2]};
            const auto move = [&](int d, force_t& lo, force_t& hi) {
                const force_t slack = coordinate_slack(lo, hi, box, d);
                lo += shift[d] - slack;
                hi += shift[d] + slack;
            };
            move(0, lo_x, hi_x);
            move(1, lo_y, hi_y);
            move(2, lo_z, hi_z);
        }
    }
    auto subgroup = warp::subgroup();
    lo_x = warp::reduce(subgroup, lo_x, warp::Min<force_t>{});
    hi_x = warp::reduce(subgroup, hi_x, warp::Max<force_t>{});
    lo_y = warp::reduce(subgroup, lo_y, warp::Min<force_t>{});
    hi_y = warp::reduce(subgroup, hi_y, warp::Max<force_t>{});
    lo_z = warp::reduce(subgroup, lo_z, warp::Min<force_t>{});
    hi_z = warp::reduce(subgroup, hi_z, warp::Max<force_t>{});

    if (lane == 0)
    {
        large_bounds[group] = lo_x;
        large_bounds[num_groups + group] = lo_y;
        large_bounds[2 * num_groups + group] = lo_z;
        large_bounds[3 * num_groups + group] = hi_x;
        large_bounds[4 * num_groups + group] = hi_y;
        large_bounds[5 * num_groups + group] = hi_z;
    }
}
} // namespace

void launch_large_cluster_bounds(ClusterBounds bounds, int num_clusters, force_t* large_bounds, cudaStream_t stream,
                                 const Box* nearest ATV_REBUILD_GATE_PARAM)
{
    if (num_clusters <= 0)
        return;
    int num_groups = (num_clusters + (kClusterSize - 1)) / kClusterSize;
    int grid = ATV::cuda::grid_size(num_groups * kClusterSize);
    large_cluster_bounds_k<<<grid, ATV::cuda::kDefaultBlock, 0, stream>>>(
        bounds, num_clusters, large_bounds, nearest != nullptr, nearest ? *nearest : Box {} ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

namespace
{
// The rounded image is monotone in the separation, including at
// half-cell ties. Bound it using exactly the mask kernel's operations
// on the same primary coordinates, freshly scattered for this rebuild.
template <typename T>
__device__ __forceinline__ std::uint8_t tile_image(ClusterBounds b, int i, int j, const BoxGeometry<T>& box)
{
    auto axis = [](T lo_i, T hi_i, T lo_j, T hi_j, T inv_l) {
        const T lo = nearbyint((lo_j - hi_i) * inv_l);
        const T hi = nearbyint((hi_j - lo_i) * inv_l);
        return lo == hi && fabs(lo) <= T(1) ? static_cast<int>(lo) + 1 : 3;
    };
    const int x = axis(b.min_x[i], b.max_x[i], b.min_x[j], b.max_x[j], box.inv_l[0]);
    const int y = axis(b.min_y[i], b.max_y[i], b.min_y[j], b.max_y[j], box.inv_l[1]);
    const int z = axis(b.min_z[i], b.max_z[i], b.min_z[j], b.max_z[j], box.inv_l[2]);
    if (x == 3 || y == 3 || z == 3)
        return kPairwiseImage;
    return static_cast<std::uint8_t>(x | (y << 2) | (z << 4));
}

template <bool Ortho, bool CountOnly, bool ShareImages, typename T>
__global__ __launch_bounds__(ATV::cuda::kDefaultBlock) void fill_pairs(
    ClusterBounds bounds, const force_t* __restrict__ large_bounds, int num_clusters, bool periodic,
    T cutoff_plus_skin_sq, cuda::Box box_arg, int* __restrict__ row_ptr, int* __restrict__ col_idx,
    int* __restrict__ owner, const Control* image_control, int* __restrict__ pair_counts,
    const int* __restrict__ overflow ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const auto box = box_arg.current().as<T>();
    int ci = (blockIdx.x * blockDim.x + threadIdx.x) / kClusterSize;
    int lane = threadIdx.x % kClusterSize;
    if (ci >= num_clusters)
        return;
    if constexpr (!CountOnly)
    {
        // An outgrown reserve empties the CSR: no consumer may read past it.
        // Uniform across the grid; each warp writes only its own offset.
        if (*overflow)
        {
            if (lane == 0)
            {
                row_ptr[ci] = 0;
                if (ci == 0)
                    row_ptr[num_clusters] = 0;
            }
            return;
        }
    }
    const int num_groups = (num_clusters + (kClusterSize - 1)) / kClusterSize;
    const ClusterBounds large = group_bounds(large_bounds, num_groups);
    auto* images = ShareImages ? image_control->mask_images : nullptr;
    int count = 0;
    int write_offset = CountOnly ? 0 : row_ptr[ci];
    for (int base = 0; base < num_groups; base += kClusterSize)
    {
        int group = base + lane;
        bool possible = group < num_groups &&
                        bounds_interact<Ortho, T>(bounds, ci, large, group, periodic, cutoff_plus_skin_sq, box);
        auto groups = warp::ballot(possible);
        while (groups)
        {
            int group_idx = base + warp::first_set(groups) - 1;
            groups &= groups - 1;
            int cj = group_idx * kClusterSize + lane;
            bool passes = cj < num_clusters &&
                          bounds_interact<Ortho, T>(bounds, ci, bounds, cj, periodic, cutoff_plus_skin_sq, box);
            const auto accepted = warp::ballot(passes);
            int batch_count = warp::popcount(accepted);
            if constexpr (!CountOnly)
            {
                if (passes)
                {
                    int prefix = warp::popcount(accepted & (warp::lane_bit(lane) - 1));
                    col_idx[write_offset + prefix] = cj;
                    owner[write_offset + prefix] = ci;
                    if (images)
                        images[write_offset + prefix] = tile_image(bounds, ci, cj, box);
                }
                write_offset += batch_count;
            }
            count += batch_count;
        }
    }
    if constexpr (CountOnly)
    {
        if (lane == 0)
            pair_counts[ci] = count;
    }
}
} // namespace

template <typename T>
void launch_fill_cluster_pairs(ClusterBounds bounds, const force_t* large_bounds, int num_clusters, bool periodic,
                               T cutoff_plus_skin_sq, cuda::Box box, int* row_ptr, int* col_idx, int* owner,
                               const Control* image_control, const int* overflow,
                               cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (num_clusters <= 0)
        return;
    int grid = ATV::cuda::grid_size(num_clusters * kClusterSize);
    int block = ATV::cuda::kDefaultBlock;
    if (box.ortho && image_control)
    {
        fill_pairs<true, false, true, T><<<grid, block, 0, stream>>>(
            bounds, large_bounds, num_clusters, periodic, cutoff_plus_skin_sq, box, row_ptr, col_idx, owner,
            image_control, nullptr, overflow ATV_REBUILD_GATE_ARG);
    }
    else if (box.ortho)
    {
        fill_pairs<true, false, false, T><<<grid, block, 0, stream>>>(bounds, large_bounds, num_clusters, periodic,
                                                                      cutoff_plus_skin_sq, box, row_ptr, col_idx, owner,
                                                                      nullptr, nullptr, overflow ATV_REBUILD_GATE_ARG);
    }
    else
    {
        fill_pairs<false, false, false, T>
            <<<grid, block, 0, stream>>>(bounds, large_bounds, num_clusters, periodic, cutoff_plus_skin_sq, box,
                                         row_ptr, col_idx, owner, nullptr, nullptr, overflow ATV_REBUILD_GATE_ARG);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void launch_count_cluster_pairs(ClusterBounds bounds, const force_t* large_bounds, int num_clusters, bool periodic,
                                T cutoff_plus_skin_sq, cuda::Box box, int* pair_counts,
                                cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (num_clusters <= 0)
        return;
    int grid = ATV::cuda::grid_size(num_clusters * kClusterSize);
    int block = ATV::cuda::kDefaultBlock;
    if (box.ortho)
    {
        fill_pairs<true, true, false, T>
            <<<grid, block, 0, stream>>>(bounds, large_bounds, num_clusters, periodic, cutoff_plus_skin_sq, box,
                                         nullptr, nullptr, nullptr, nullptr, pair_counts, nullptr ATV_REBUILD_GATE_ARG);
    }
    else
    {
        fill_pairs<false, true, false, T>
            <<<grid, block, 0, stream>>>(bounds, large_bounds, num_clusters, periodic, cutoff_plus_skin_sq, box,
                                         nullptr, nullptr, nullptr, nullptr, pair_counts, nullptr ATV_REBUILD_GATE_ARG);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

namespace
{
__global__ void close_csr_k(int* __restrict__ row_ptr, const int* __restrict__ pair_counts, int num_clusters,
                            int capacity, int* __restrict__ overflow, ForceFault* fault ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const int total = num_clusters > 0 ? row_ptr[num_clusters - 1] + pair_counts[num_clusters - 1] : 0;
    row_ptr[num_clusters] = total;
    const bool outgrown = total > capacity;
    *overflow = static_cast<int>(outgrown);
    if (outgrown)
        raise_capacity_fault(fault, total);
}
} // namespace

void launch_close_csr(int* row_ptr, const int* pair_counts, int num_clusters, int capacity, int* overflow,
                      ForceFault* fault, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    close_csr_k<<<1, 1, 0, stream>>>(row_ptr, pair_counts, num_clusters, capacity, overflow,
                                     fault ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

namespace
{
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_fill_cluster_pairs =
    reinterpret_cast<const void*>(&launch_fill_cluster_pairs<force_t>);
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_count_cluster_pairs =
    reinterpret_cast<const void*>(&launch_count_cluster_pairs<force_t>);
} // namespace

} // namespace ATV::cuda::md::nlist
