/// @file cuda/potentials/packed_tiles.cu
/// @brief Search for the packed tiles and the listed pairs (the rebuild-time
///        half of the cluster-tile engine, `internal/cluster_tile.cuh`).

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstddef>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "cluster_bounds.cuh"
#include "internal/packed_tiles.cuh"
#include "nlist_data.cuh"

namespace ATV::cuda
{
namespace
{
using md::nlist::ClusterBounds;
using md::nlist::kClusterSize;
using md::nlist::TileSource;

// A queue takes up to 32 entries while it holds fewer than 32.
constexpr int kQueue = 2 * kClusterSize;
// Warps that share the work of one I cluster. A few thousand clusters alone
// would leave most of a large device waiting for the latency of single warps.
// Once the clusters fill the device, sharing only adds waits.
constexpr int kManyWarps = 8;
constexpr int kFewWarps = 4;
// Bits that tell which slots the cluster may exclude. A wrong hit costs a
// lookup, and 32 atoms have a few hundred excluded partners.
constexpr unsigned kSignatureWords = 128;

// Each pair of clusters belongs to one of the two. The parity of the sum
// decides which, so that every cluster owns about half of its neighbors
// instead of the first one all and the last one none.
__device__ __forceinline__ bool owns(int ci, int cj) { return ((ci ^ cj) & 1) != 0 ? ci < cj : ci >= cj; }

// Exchange the rows and columns of a 32x32 bit matrix held one row per lane.
__device__ __forceinline__ unsigned transpose(unsigned row)
{
    const int lane = warp::lane();
    unsigned low = 0x0000ffffu;
#pragma unroll
    for (int width = kClusterSize / 2; width > 0; width >>= 1, low ^= low << width)
    {
        const unsigned other = warp::shuffle_xor(row, width);
        row = (lane & width) != 0 ? (row & ~low) | ((other >> width) & low) : (row & low) | ((other << width) & ~low);
    }
    return row;
}

// Entries wait in shared memory until 32 of them fill the warp.
struct Queue
{
    int head = 0, count = 0; // Uniform in the warp.
    __device__ __forceinline__ int front() const { return (head + warp::lane()) % kQueue; }
    __device__ __forceinline__ int slot(unsigned taken) const
    {
        return (head + count + warp::popcount(taken & (warp::lane_bit(warp::lane()) - 1))) % kQueue;
    }
    __device__ __forceinline__ void drop(int entries)
    {
        head = (head + entries) % kQueue;
        count -= entries;
    }
};

// A coordinate and what the atom adds to the search radius, read in one load.
struct alignas(4 * sizeof(force_t)) SearchSite
{
    force_t x, y, z, reach;
};

struct Column
{
    int slot;
    unsigned bits;
};

__device__ void emit_tile(const internal::PackedTiles& out, int ci, Column column)
{
    int tile = 0;
    if (warp::lane() == 0)
        tile = atomicAdd(&out.counts->found_tiles, 1);
    tile = warp::shuffle(tile, 0);
    if (tile >= out.capacity)
        return;
    const std::size_t at = static_cast<std::size_t>(tile) * kClusterSize + warp::lane();
    out.j[at] = column.slot;
    out.masks[at] = transpose(column.bits);
    if (warp::lane() == 0)
        out.ci[tile] = ci;
}

// False when the list is full.
__device__ bool emit_pairs(const internal::PackedTiles& out, int ci, Column column)
{
    int mine = warp::popcount(column.bits);
    int before = mine;
#pragma unroll
    for (int width = 1; width < kClusterSize; width <<= 1)
    {
        const int other = warp::shuffle(before, (warp::lane() - width) & (kClusterSize - 1));
        if (warp::lane() >= width)
            before += other;
    }
    const int total = warp::shuffle(before, kClusterSize - 1);
    int first = 0;
    if (warp::lane() == 0)
        first = atomicAdd(&out.counts->found_pairs, total);
    first = warp::shuffle(first, 0);
    if (first > out.pair_capacity - total)
    {
        // The counter never falls, so at most this one range is cut off.
        for (int at = first + warp::lane(); at < out.pair_capacity; at += kClusterSize)
            out.pairs[at] = {-1, -1};
        return false;
    }
    for (int at = first + before - mine; mine > 0; --mine, ++at)
    {
        const int i = warp::first_set(column.bits) - 1;
        column.bits &= column.bits - 1;
        out.pairs[at] = {ci * kClusterSize + i, column.slot};
    }
    return true;
}

// Partners of one atom row that are live, as slots: every `stride`-th one.
template <class Visit>
__device__ __forceinline__ void for_each_excluded(const TileSource& s, int atom, int live_rows, int start, int stride,
                                                  Visit visit)
{
    for (int e = s.excl_offsets[atom] + start; e < s.excl_offsets[atom + 1]; e += stride)
    {
        const int partner = s.excl_partners[e];
        if (partner >= 0 && partner < live_rows)
            visit(s.atom_slot[partner]);
    }
}

template <bool Ortho, int kWarps>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one block carries one cluster through all stages.
__global__ __launch_bounds__(kWarps* kClusterSize) void search_tiles_k(TileSource s,
                                                                       internal::PackedTiles out ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    using T = force_t;
    constexpr int kSearchBlock = kWarps * kClusterSize;
    // Candidate clusters of one round: a warp adds at most 32 at a time.
    constexpr int kCandidates = 2 * kSearchBlock;
    const int ci = blockIdx.x;
    const int lane = warp::lane();
    const int self = threadIdx.x / kClusterSize;
    const int first = ci * kClusterSize;
    const int ai = s.orig_index[first + lane];
    const unsigned live_i = warp::ballot(ai >= 0);
    if (live_i == 0)
        return;
    const auto box = s.box.current().as<T>();
    const int live_rows = s.live_atoms != nullptr ? min(s.num_rows, *s.live_atoms) : s.num_rows;
    // Rounding of coordinates must not lose a pair at the very edge. An I
    // atom brings the cutoff and its buffer, a J atom only its buffer.
    constexpr T kEdge = T(1) + T(5e-6);
    const T reach_i = ai >= 0 ? (s.cutoff + s.buffer[first + lane]) * kEdge : T(0);
    const T widest_i = warp::reduce(warp::subgroup(), reach_i, warp::Max<T>{});
    const T radius = widest_i + *s.largest_buffer * kEdge;
    const T search_sq = radius * radius;

    const T lo[3] = {s.bounds.min_x[ci], s.bounds.min_y[ci], s.bounds.min_z[ci]};
    const T hi[3] = {s.bounds.max_x[ci], s.bounds.max_y[ci], s.bounds.max_z[ci]};
    const T half[3] = {T(0.5) * (hi[0] - lo[0]), T(0.5) * (hi[1] - lo[1]), T(0.5) * (hi[2] - lo[2])};
    const T center[3] = {lo[0] + half[0], lo[1] + half[1], lo[2] + half[2]};
    // An atom in reach of the I cluster is displaced from its center by at
    // most half + radius. Where the fractional coordinates of all such
    // displacements lie inside (-1/2, 1/2), the minimum image relative to
    // the center is the only one in reach: J atoms take it once, for all I.
    bool single = true;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        const T* b = box.inv_cell + 3 * k;
        const T reach = fabs(b[0]) * half[0] + fabs(b[1]) * half[1] + fabs(b[2]) * half[2] +
                        radius * sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        const T far = fabs(b[0] * center[0]) + fabs(b[1] * center[1]) + fabs(b[2] * center[2]);
        single = single && reach + T(64) * ::cuda::std::numeric_limits<T>::epsilon() * (far + 2) < T(0.5);
    }
    const T origin[3] = {single ? center[0] : T(0), single ? center[1] : T(0), single ? center[2] : T(0)};
    T xi = s.x[first + lane] - origin[0];
    T yi = s.y[first + lane] - origin[1];
    T zi = s.z[first + lane] - origin[2];
    if (single)
        box.min_image(xi, yi, zi);

    // The slots of all excluded partners, hashed to one bit each. A J atom
    // whose bit is clear has none here; the others look their partners up.
    __shared__ unsigned signature[kSignatureWords];
    for (unsigned word = threadIdx.x; word < kSignatureWords; word += blockDim.x)
        signature[word] = 0;
    __shared__ SearchSite sites[kClusterSize];
    if (self == 0)
        sites[lane] = {xi, yi, zi, reach_i};
    __syncthreads();
    if (s.excl_offsets != nullptr && ai >= 0)
    {
        for_each_excluded(s, ai, live_rows, self, kWarps, [&](int slot) {
            atomicOr(&signature[slot / kClusterSize % kSignatureWords], warp::lane_bit(slot % kClusterSize));
        });
    }

    __shared__ SearchSite all_near[kWarps][kQueue];
    __shared__ int all_near_slot[kWarps][kQueue];
    __shared__ Column all_dense[kWarps][kQueue], all_sparse[kWarps][kQueue];
    SearchSite* const near_site = all_near[self];
    int* const near_slot = all_near_slot[self];
    Column *const dense_column = all_dense[self], *const sparse_column = all_sparse[self];
    Queue near{}, dense{}, sparse{};

    const auto push = [&](Queue& queue, Column* columns, Column column, bool take) {
        const unsigned taken = warp::ballot(take);
        if (take)
            columns[queue.slot(taken)] = column;
        queue.count += warp::popcount(taken);
    };
    // The next 32 columns of a queue, or its last ones and padding.
    const auto pop = [&](Queue& queue, const Column* columns) {
        warp::sync();
        const Column column = lane < queue.count ? columns[queue.front()] : Column{-1, 0u};
        warp::sync();
        queue.drop(min(queue.count, kClusterSize));
        return column;
    };
    const auto list = [&](Column column) {
        if (!emit_pairs(out, ci, column))
            emit_tile(out, ci, column);
    };

    // The exact test of the next 32 J atoms against the whole I cluster.
    const auto examine = [&] {
        warp::sync();
        const bool live = lane < near.count;
        const int at = near.front();
        const SearchSite j = near_site[at];
        Column column{live ? near_slot[at] : -1, 0u};
        warp::sync();
        near.drop(min(near.count, kClusterSize));
        unsigned bits = 0;
        if (single)
        {
#pragma unroll
            for (int i = 0; i < kClusterSize; ++i)
            {
                const SearchSite site = sites[i];
                const T dx = site.x - j.x;
                const T dy = site.y - j.y;
                const T dz = site.z - j.z;
                const T reach = site.reach + j.reach;
                if (dx * dx + dy * dy + dz * dz < reach * reach)
                    bits |= warp::lane_bit(i);
            }
        }
        else
        {
#pragma unroll 4
            for (int i = 0; i < kClusterSize; ++i)
            {
                const SearchSite site = sites[i];
                T dx = j.x - site.x;
                T dy = j.y - site.y;
                T dz = j.z - site.z;
                box.min_image(dx, dy, dz);
                const T reach = site.reach + j.reach;
                if (dx * dx + dy * dy + dz * dz < reach * reach)
                    bits |= warp::lane_bit(i);
            }
        }
        bits = live ? bits & live_i : 0u;
        const int cj = column.slot / kClusterSize;
        const unsigned own = warp::lane_bit(column.slot % kClusterSize);
        if (live && cj == ci)
            bits &= own - 1;
        if (bits != 0 && (signature[cj % kSignatureWords] & own) != 0)
        {
            for_each_excluded(s, s.orig_index[column.slot], live_rows, 0, 1, [&](int slot) {
                if (slot / kClusterSize == ci)
                    bits &= ~warp::lane_bit(slot % kClusterSize);
            });
        }
        column.bits = bits;
        const int partners = warp::popcount(bits);
        push(dense, dense_column, column, partners > out.sparse_limit);
        if (dense.count >= kClusterSize)
            emit_tile(out, ci, pop(dense, dense_column));
        if (out.sparse_limit > 0)
        {
            push(sparse, sparse_column, column, partners > 0 && partners <= out.sparse_limit);
            if (sparse.count >= kClusterSize)
                list(pop(sparse, sparse_column));
        }
    };

    // The J atoms of one candidate cluster that the box of the I cluster
    // does not reject.
    const auto enqueue = [&](int cj) {
        const int sj = cj * kClusterSize + lane;
        T x = s.x[sj] - origin[0];
        T y = s.y[sj] - origin[1];
        T z = s.z[sj] - origin[2];
        bool close = s.orig_index[sj] >= 0;
        const T reach_j = s.buffer[sj] * kEdge;
        if (single)
        {
            box.min_image(x, y, z);
            const T gx = fmax(T(0), fabs(x) - half[0]);
            const T gy = fmax(T(0), fabs(y) - half[1]);
            const T gz = fmax(T(0), fabs(z) - half[2]);
            const T reach = widest_i + reach_j;
            close = close && gx * gx + gy * gy + gz * gz < reach * reach;
        }
        const unsigned taken = warp::ballot(close);
        if (close)
        {
            const int at = near.slot(taken);
            near_site[at] = {x, y, z, reach_j};
            near_slot[at] = sj;
        }
        near.count += warp::popcount(taken);
    };

    __shared__ int candidates[kCandidates];
    __shared__ int found, next;
    const int num_groups = (s.num_clusters + (kClusterSize - 1)) / kClusterSize;
    const ClusterBounds large = md::nlist::group_bounds(s.large_bounds, num_groups);
    int base = -kClusterSize;
    unsigned groups = 0;
    bool searching = true;
    while (searching)
    {
        __syncthreads();
        if (threadIdx.x == 0)
            found = next = 0;
        __syncthreads();
        // All warps walk the same groups, each tests the clusters of its own.
        int stored = 0;
        while (searching && stored <= kCandidates - kSearchBlock)
        {
            int mine = -1;
            for (int turn = 0; turn < kWarps && searching;)
            {
                if (groups == 0)
                {
                    base += kClusterSize;
                    searching = base < num_groups;
                    if (searching)
                    {
                        const int group = base + lane;
                        groups = warp::ballot(group < num_groups &&
                                              md::nlist::bounds_interact<Ortho, T>(s.bounds, ci, large, group,
                                                                                   s.periodic, search_sq, box));
                    }
                    continue;
                }
                if (turn == self)
                    mine = base + warp::first_set(groups) - 1;
                groups &= groups - 1;
                ++turn;
            }
            if (mine >= 0)
            {
                const int candidate = mine * kClusterSize + lane;
                const bool reached =
                    candidate < s.num_clusters && owns(ci, candidate) &&
                    md::nlist::bounds_interact<Ortho, T>(s.bounds, ci, s.bounds, candidate, s.periodic, search_sq, box);
                const unsigned clusters = warp::ballot(reached);
                int start = 0;
                if (lane == 0)
                    start = atomicAdd(&found, warp::popcount(clusters));
                start = warp::shuffle(start, 0);
                if (reached)
                    candidates[start + warp::popcount(clusters & (warp::lane_bit(lane) - 1))] = candidate;
            }
            __syncthreads();
            stored = found;
            __syncthreads();
        }
        while (true)
        {
            int take = 0;
            if (lane == 0)
                take = atomicAdd(&next, 1);
            take = warp::shuffle(take, 0);
            if (take >= stored)
                break;
            enqueue(candidates[take]);
            if (near.count >= kClusterSize)
                examine();
        }
    }
    if (near.count > 0)
        examine();

    // The warps put their last columns together, the sparse ones behind the
    // dense ones, where they fill the padding of the last tile for free.
    __shared__ int dense_rest[kWarps], sparse_rest[kWarps];
    __shared__ Column rest[2 * kSearchBlock];
    if (lane == 0)
    {
        dense_rest[self] = dense.count;
        sparse_rest[self] = sparse.count;
    }
    __syncthreads();
    int dense_start = 0;
    int sparse_start = 0;
    int dense_total = 0;
    int total = 0;
#pragma unroll
    for (int other = 0; other < kWarps; ++other)
    {
        if (other < self)
        {
            dense_start += dense_rest[other];
            sparse_start += sparse_rest[other];
        }
        dense_total += dense_rest[other];
        total += dense_rest[other] + sparse_rest[other];
    }
    if (lane < dense.count)
        rest[dense_start + lane] = dense_column[dense.front()];
    if (lane < sparse.count)
        rest[dense_total + sparse_start + lane] = sparse_column[sparse.front()];
    __syncthreads();
    for (int begin = self * kClusterSize; begin < total; begin += kSearchBlock)
    {
        const Column column = begin + lane < total ? rest[begin + lane] : Column{-1, 0u};
        if (begin < dense_total)
            emit_tile(out, ci, column);
        else
            list(column);
    }
}

// Publish what the search found and clear the counters for the next one.
__global__ void publish_counts_k(internal::PackedTiles out, ForceFault* fault ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    auto& counts = *out.counts;
    const bool outgrown = counts.found_tiles > out.capacity;
    if (outgrown)
        raise_capacity_fault(fault, counts.found_tiles);
    counts.tiles = outgrown ? 0 : counts.found_tiles;
    counts.pairs = outgrown ? 0 : min(counts.found_pairs, out.pair_capacity);
    if (out.step_time != nullptr)
    {
        // Another pair style may add its own part.
        atomicAdd(out.step_time,
                  static_cast<float>(counts.tiles) * out.tile_time + static_cast<float>(counts.pairs) * out.pair_time);
    }
    counts.found_tiles = counts.found_pairs = 0;
}

} // namespace

void internal::search_tiles(const TileSource& source, const PackedTiles& out, ForceFault* fault,
                            cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (source.num_clusters > 0)
    {
        const auto launch = [&]<bool Ortho>() {
            const auto with = [&]<int Warps>() {
                search_tiles_k<Ortho, Warps>
                    <<<source.num_clusters, Warps * kClusterSize, 0, stream>>>(source, out ATV_REBUILD_GATE_ARG);
            };
            const int held = resident_blocks(search_tiles_k<Ortho, kManyWarps>, kManyWarps * kClusterSize);
            if (source.num_clusters <= held)
                with.template operator()<kManyWarps>();
            else
                with.template operator()<kFewWarps>();
        };
        if (source.box.ortho)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    publish_counts_k<<<1, 1, 0, stream>>>(out, fault ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace ATV::cuda
