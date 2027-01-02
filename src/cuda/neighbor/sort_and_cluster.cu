/// @file cuda/neighbor/sort_and_cluster.cu
/// @brief Hilbert-key sorting and cluster grouping kernels.
#include "hilbert.cuh"
#include "nlist_impl.cuh"
#ifdef ATV_GPU_HIP
#include <hipcub/block/block_radix_sort.hpp>
#endif
#include "triclinic.cuh"

#include "atomiverse/cuda/frame/types.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::md::nlist
{

// ---------------------------------------------------------------------------
// Kernel: Compute Hilbert keys from SoA positions
// ---------------------------------------------------------------------------

namespace
{
template <typename T>
__global__ void compute_spatial_keys(const pos_t* __restrict__ pos_x, const pos_t* __restrict__ pos_y,
                                     const pos_t* __restrict__ pos_z, int num_atoms, const int* __restrict__ live_atoms,
                                     const force_t* __restrict__ inv_cell, bool periodic,
                                     uint32_t* __restrict__ spatial_keys,
                                     int* __restrict__ atom_indices ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_atoms)
        return;
    if (live_atoms != nullptr && i >= *live_atoms)
    {
        // The largest 30-bit key: the stable sort keeps it after every live
        // row (all of which have smaller indices).
        spatial_keys[i] = (1u << kSpatialKeyBits) - 1u;
        atom_indices[i] = i;
        return;
    }

    T rx = pos_x[i];
    T ry = pos_y[i];
    T rz = pos_z[i];

    // Cartesian → fractional
    Vec3<T> frac = cart_to_frac(rx, ry, rz, inv_cell);

    if (periodic)
    {
        frac.x = wrap_frac(frac.x);
        frac.y = wrap_frac(frac.y);
        frac.z = wrap_frac(frac.z);
    }
    else
    {
        // For non-periodic, clamp to [0, 1)
        frac.x = clamp01(frac.x);
        frac.y = clamp01(frac.y);
        frac.z = clamp01(frac.z);
    }

    spatial_keys[i] = hilbert_from_frac(frac.x, frac.y, frac.z);
    atom_indices[i] = i;
}
} // namespace

template <typename T>
void launch_compute_spatial_keys(const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z, int num_atoms,
                                 const int* live_atoms, const force_t* inv_cell, bool periodic, uint32_t* spatial_keys,
                                 int* atom_indices, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (num_atoms == 0)
        return;
    int block = ATV::cuda::kDefaultBlock;
    int grid = (num_atoms + block - 1) / block;
    compute_spatial_keys<T><<<grid, block, 0, stream>>>(pos_x, pos_y, pos_z, num_atoms, live_atoms, inv_cell, periodic,
                                                        spatial_keys, atom_indices ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// CUB radix sort wrapper — temp storage owned by DeviceVector
// ---------------------------------------------------------------------------

void launch_exclusive_sum(const int* input, int* output, int num_items, DeviceVector<char>& temp, cudaStream_t stream)
{
    size_t needed = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, needed, input, output, num_items, stream);
    if (needed > temp.capacity())
    {
        throw std::runtime_error("NeighborList: CUB scan scratch exceeds build-time capacity");
    }
    size_t avail = temp.capacity();
    cub::DeviceScan::ExclusiveSum(temp.data(), avail, input, output, num_items, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
}

#ifdef ATV_GPU_HIP
namespace
{
constexpr int kSortBlock = kDefaultBlock;
constexpr int kSortItems = 4;
constexpr int kSortTile = kSortBlock * kSortItems;
constexpr int kMergeFanout = 4;

__global__ void sort_spatial_tiles(const uint32_t* keys, const int* values, uint32_t* sorted_keys, int* sorted_values,
                                   int count ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    using Sort = hipcub::BlockRadixSort<uint32_t, kSortBlock, kSortItems, int>;
    __shared__ Sort::TempStorage storage;
    uint32_t local_keys[kSortItems];
    int local_values[kSortItems];
    const int base = blockIdx.x * kSortTile + threadIdx.x * kSortItems;
    for (int j = 0; j < kSortItems; ++j)
    {
        const int i = base + j;
        local_keys[j] = i < count ? keys[i] : UINT32_MAX;
        local_values[j] = i < count ? values[i] : -1;
    }
    Sort(storage).Sort(local_keys, local_values);
    for (int j = 0; j < kSortItems; ++j)
    {
        const int i = base + j;
        if (i < count)
        {
            sorted_keys[i] = local_keys[j];
            sorted_values[i] = local_values[j];
        }
    }
}

__global__ void merge_spatial_tiles(const uint32_t* keys, const int* values, uint32_t* merged_keys, int* merged_values,
                                    int count, long long width ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const long long base = (i / (kMergeFanout * width)) * (kMergeFanout * width);
    const int run = (i - base) / width;
    const auto key = keys[i];
    int output = i - run * width;
    // Rank within this group. Runs to the left precede this entry on ties.
    for (int other = 0; other < kMergeFanout; ++other)
    {
        const long long first = base + other * width;
        if (other == run || first >= count)
            continue;
        int lo = static_cast<int>(first);
        int hi = static_cast<int>(min(first + width, static_cast<long long>(count)));
        while (lo < hi)
        {
            const int mid = lo + (hi - lo) / 2;
            if (keys[mid] < key || (other < run && keys[mid] == key))
                lo = mid + 1;
            else
                hi = mid;
        }
        output += lo - static_cast<int>(first);
    }
    merged_keys[output] = key;
    merged_values[output] = values[i];
}
} // namespace
#endif

void launch_radix_sort(uint32_t* keys_in, uint32_t* keys_out, int* values_in, int* values_out, int num_items,
                       int key_bits, DeviceVector<char>& temp, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
#ifdef ATV_GPU_HIP
    if (rebuild_gate != nullptr)
    {
        if (num_items == 0)
            return;
        // A block sort reads and writes only its own tile, so it may
        // sort in place. Choose the first destination so the last merge
        // writes the output and no gated copy is needed.
        bool start_in_place = false;
        for (long long width = kSortTile; width < num_items; width *= kMergeFanout)
            start_in_place = !start_in_place;
        auto* keys = start_in_place ? keys_in : keys_out;
        auto* values = start_in_place ? values_in : values_out;
        auto* next_keys = start_in_place ? keys_out : keys_in;
        auto* next_values = start_in_place ? values_out : values_in;
        sort_spatial_tiles<<<grid_size(num_items, kSortTile), kSortBlock, 0, stream>>>(keys_in, values_in, keys, values,
                                                                                       num_items, rebuild_gate);
        ATV_CUDA_CHECK(cudaGetLastError());
        const int grid = grid_size(num_items, kSortBlock);
        for (long long width = kSortTile; width < num_items; width *= kMergeFanout)
        {
            merge_spatial_tiles<<<grid, kSortBlock, 0, stream>>>(keys, values, next_keys, next_values, num_items, width,
                                                                 rebuild_gate);
            ATV_CUDA_CHECK(cudaGetLastError());
            std::swap(keys, next_keys);
            std::swap(values, next_values);
        }
        return;
    }
#endif
    // Query required temp size
    size_t needed = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, needed, keys_in, keys_out, values_in, values_out, num_items,
                                    kSpatialKeyBits - key_bits, kSpatialKeyBits, stream);
    if (needed > temp.capacity())
    {
        throw std::runtime_error("NeighborList: CUB sort scratch exceeds build-time capacity");
    }
    size_t avail = temp.capacity();
    cub::DeviceRadixSort::SortPairs(temp.data(), avail, keys_in, keys_out, values_in, values_out, num_items,
                                    kSpatialKeyBits - key_bits, kSpatialKeyBits, stream);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// CUB temp byte query — used by NeighborList::build() to pre-allocate
// sort/scan temps so launch() never trips the resize-cudaMalloc path.
// ---------------------------------------------------------------------------

CubTempBytes query_cub_temp_bytes(int num_atoms, int num_clusters)
{
    CubTempBytes out{0, 0, 0};
    if (num_atoms > 0)
    {
        // Radix sort of `num_atoms` Hilbert keys (uint32 keys + int values).
        uint32_t* dummy_keys = nullptr;
        int* dummy_values = nullptr;
        cub::DeviceRadixSort::SortPairs(nullptr, out.sort_bytes, dummy_keys, dummy_keys, dummy_values, dummy_values,
                                        num_atoms, 0, kSpatialKeyBits, cudaStream_t{nullptr});
        // Exclusive sum over `num_atoms` ints (largest scan path).
        int* dummy_in = nullptr;
        int* dummy_out = nullptr;
        cub::DeviceScan::ExclusiveSum(nullptr, out.scan_bytes_atoms, dummy_in, dummy_out, num_atoms,
                                      cudaStream_t{nullptr});
    }
    if (num_clusters > 0)
    {
        // Exclusive sum over `num_clusters` ints (used by row_ptr build).
        int* dummy_in = nullptr;
        int* dummy_out = nullptr;
        cub::DeviceScan::ExclusiveSum(nullptr, out.scan_bytes_clusters, dummy_in, dummy_out, num_clusters,
                                      cudaStream_t{nullptr});
    }
    return out;
}

// ---------------------------------------------------------------------------
// Fused kernel: Scatter to cluster SoA + AABB (replaces separate K4+K5)
// ---------------------------------------------------------------------------

namespace
{
template <typename T>
__global__ void scatter_and_aabb(const int* __restrict__ sorted_indices, const pos_t* __restrict__ src_x,
                                 const pos_t* __restrict__ src_y, const pos_t* __restrict__ src_z, int num_rows,
                                 const int* __restrict__ live_atoms, int num_clusters, pos_t* __restrict__ dst_x,
                                 pos_t* __restrict__ dst_y, pos_t* __restrict__ dst_z, int* __restrict__ original_index,
                                 int* __restrict__ atom_slot, int* __restrict__ cluster_count,
                                 force_t* __restrict__ min_x, force_t* __restrict__ min_y, force_t* __restrict__ min_z,
                                 force_t* __restrict__ max_x, force_t* __restrict__ max_y, force_t* __restrict__ max_z,
                                 SearchLayout search ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid % kClusterSize;
    int ci = tid / kClusterSize;

    if (ci >= num_clusters)
        return;
    const int num_atoms = live_atoms != nullptr ? min(num_rows, *live_atoms) : num_rows;

    int i = ci * kClusterSize + lane;
    bool valid = (i < num_atoms);

    // Scatter
    T vx;
    T vy;
    T vz;
    T huge = T(1e30);

    if (valid)
    {
        int old_idx = sorted_indices[i];
        vx = src_x[old_idx];
        vy = src_y[old_idx];
        vz = src_z[old_idx];
        dst_x[i] = vx;
        dst_y[i] = vy;
        dst_z[i] = vz;
        original_index[i] = old_idx;
        atom_slot[old_idx] = i;
        if (search.buffer)
            search.buffer[i] = search.sizes[search.mass ? mass_class(search.mass[old_idx]) : 0];
    }
    else
    {
        vx = huge;
        vy = huge;
        vz = huge;
        dst_x[i] = huge;
        dst_y[i] = huge;
        dst_z[i] = huge;
        original_index[i] = -1;
    }

    // Cluster count
    if (lane == 0)
    {
        int first = ci * kClusterSize;
        int last = first + kClusterSize;
        last = min(last, num_atoms);
        cluster_count[ci] = (last > first) ? (last - first) : 0;
    }

    // An atom that crossed the edge of the cell since the sort must not
    // stretch the box of its cluster over the whole cell. Live rows come
    // first, so lane 0 has an atom if any lane does.
    const auto box = search.box.current().as<T>();
    if (search.nearest)
    {
        const T at[3] = {warp::shuffle(vx, 0), warp::shuffle(vy, 0), warp::shuffle(vz, 0)};
        if (valid)
        {
            T dx = vx - at[0];
            T dy = vy - at[1];
            T dz = vz - at[2];
            box.min_image(dx, dy, dz);
            vx = at[0] + dx;
            vy = at[1] + dy;
            vz = at[2] + dz;
        }
    }

    // AABB via Cooperative Groups warp reductions.
    T lo_x = valid ? vx : huge;
    T lo_y = valid ? vy : huge;
    T lo_z = valid ? vz : huge;
    T hi_x = valid ? vx : -huge;
    T hi_y = valid ? vy : -huge;
    T hi_z = valid ? vz : -huge;

    auto subgroup = warp::subgroup();
    lo_x = warp::reduce(subgroup, lo_x, warp::Min<T>{});
    hi_x = warp::reduce(subgroup, hi_x, warp::Max<T>{});
    lo_y = warp::reduce(subgroup, lo_y, warp::Min<T>{});
    hi_y = warp::reduce(subgroup, hi_y, warp::Max<T>{});
    lo_z = warp::reduce(subgroup, lo_z, warp::Min<T>{});
    hi_z = warp::reduce(subgroup, hi_z, warp::Max<T>{});

    if (lane == 0)
    {
        if (search.nearest && valid)
        {
            const auto widen = [&box](int d, T& lo, T& hi) {
                const T slack = coordinate_slack(lo, hi, box, d);
                lo -= slack;
                hi += slack;
            };
            widen(0, lo_x, hi_x);
            widen(1, lo_y, hi_y);
            widen(2, lo_z, hi_z);
        }
        min_x[ci] = lo_x;
        min_y[ci] = lo_y;
        min_z[ci] = lo_z;
        max_x[ci] = hi_x;
        max_y[ci] = hi_y;
        max_z[ci] = hi_z;
    }
}
} // namespace

template <typename T>
void launch_scatter_and_aabb(const int* sorted_indices, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z,
                             int num_atoms, const int* live_atoms, int num_clusters, pos_t* cluster_x, pos_t* cluster_y,
                             pos_t* cluster_z, int* original_index, int* atom_slot, int* cluster_count,
                             force_t* aabb_min_x, force_t* aabb_min_y, force_t* aabb_min_z, force_t* aabb_max_x,
                             force_t* aabb_max_y, force_t* aabb_max_z, cudaStream_t stream,
                             const SearchLayout& search ATV_REBUILD_GATE_PARAM)
{
    if (num_clusters == 0)
        return;
    int threads_needed = num_clusters * kClusterSize;
    int block = ATV::cuda::kDefaultBlock;
    int grid = (threads_needed + block - 1) / block;
    scatter_and_aabb<T><<<grid, block, 0, stream>>>(sorted_indices, pos_x, pos_y, pos_z, num_atoms, live_atoms,
                                                    num_clusters, cluster_x, cluster_y, cluster_z, original_index,
                                                    atom_slot, cluster_count, aabb_min_x, aabb_min_y, aabb_min_z,
                                                    aabb_max_x, aabb_max_y, aabb_max_z, search ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// ── Forced template instantiations ───────────────────────────────────
// Instantiate each launcher template over the force-path scratch type
// (the only argument the call sites use). Address-of ODR-uses the
// template, so the compiler-deduced signature is instantiated without
// a hand-written parameter list that could drift out of sync.
namespace
{
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_compute_spatial_keys =
    reinterpret_cast<const void*>(&launch_compute_spatial_keys<force_t>);
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_scatter_and_aabb =
    reinterpret_cast<const void*>(&launch_scatter_and_aabb<force_t>);
} // namespace

} // namespace ATV::cuda::md::nlist
