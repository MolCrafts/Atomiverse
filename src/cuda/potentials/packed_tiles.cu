/// @file cuda/potentials/packed_tiles.cu
/// @brief Packed-J tiles from the baked cluster CSR masks (the rebuild-time
///        half of the cluster-tile engine, `internal/cluster_tile.cuh`).
/// Algorithm reference: OpenMM findInteractingBlocks.cu, commit
/// 3a2326d0dd091229eaa4c0d7b5ad1001d5fe376e; implementation ATV-native.

#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cstddef>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "internal/packed_tiles.cuh"
#include "nlist_data.cuh"
#include "rebuild_scan.cuh"

namespace ATV::cuda {
namespace {
using md::nlist::kClusterSize;
constexpr int kPackBlock = 128;
static_assert(kPackBlock % kClusterSize == 0);
constexpr int kClustersPerBlock = kPackBlock / kClusterSize;

// OpenMM packs only J atoms that interact with an I cluster, crossing the
// original J-cluster boundaries. Here the exact baked masks are the input;
// no geometry or exclusion decision is repeated by the packer.
__device__ unsigned upper_mask(const PairList& source, int p, int ci,
                               int lane) {
    const int cj = source.cl_col_idx[p];
    unsigned bits = openmm_mask_jbits(source.cl_mask, p, lane);
    if (cj < ci)
        return 0;
    if (cj == ci)
        bits &= lane == (kClusterSize - 1)
                    ? 0u
                    : (warp::kFullSubgroup << (lane + 1));
    return bits;
}

__global__ void count_packed_tiles(PairList source, int* counts,
                                   int* valid ATV_REBUILD_GATE_PARAM) {
    ATV_REBUILD_GATE_RETURN;
    const int ci =
        blockIdx.x * (blockDim.x / kClusterSize) + threadIdx.x / kClusterSize;
    const int lane = threadIdx.x % kClusterSize;
    if (ci > source.num_clusters)
        return;
    auto subgroup = warp::subgroup();
    int columns = 0, entries = 0;
    if (ci < source.num_clusters)
        for (int p = source.cl_row_ptr[ci]; p < source.cl_row_ptr[ci + 1];
             ++p) {
            const unsigned used =
                warp::reduce(subgroup, upper_mask(source, p, ci, lane),
                             warp::BitOr<unsigned>{});
            columns += warp::popcount(used);
            entries += used != 0;
        }
    if (lane == 0) {
        counts[ci] = (columns + (kClusterSize - 1)) / kClusterSize;
        if (valid != nullptr && entries)
            atomicAdd(valid, entries);
    }
}

__global__ void fill_packed_tiles(PairList source,
                                  internal::PackedTileWorkspace out,
                                  ForceFault* fault ATV_REBUILD_GATE_PARAM) {
    ATV_REBUILD_GATE_RETURN;
    const int ci =
        blockIdx.x * (blockDim.x / kClusterSize) + threadIdx.x / kClusterSize;
    const int lane = threadIdx.x % kClusterSize;
    if (ci >= source.num_clusters)
        return;
    // A packed tile count never exceeds the CSR entry count, which the
    // neighbor list already bounds by the same reserve; guard regardless.
    const int total = out.offsets[source.num_clusters];
    if (total > out.capacity) {
        if (ci == 0 && lane == 0)
            raise_capacity_fault(fault, total);
        return;
    }
    auto subgroup = warp::subgroup();
    int tile = out.offsets[ci], column = 0;
    unsigned packed_bits = 0;
    for (int p = source.cl_row_ptr[ci]; p < source.cl_row_ptr[ci + 1]; ++p) {
        const unsigned row = upper_mask(source, p, ci, lane);
        unsigned columns = warp::reduce(subgroup, row, warp::BitOr<unsigned>{});
        while (columns) {
            const int j = warp::first_set(columns) - 1;
            columns &= columns - 1;
            if (row & (warp::lane_bit(j)))
                packed_bits |= warp::lane_bit(column);
            if (lane == column)
                out.j[static_cast<std::size_t>(tile) * kClusterSize + lane] =
                    source.cl_col_idx[p] * kClusterSize + j;
            if (++column == kClusterSize) {
                out.masks[static_cast<std::size_t>(tile) * kClusterSize
                          + lane] = packed_bits;
                if (lane == 0)
                    out.ci[tile] = ci;
                ++tile;
                column = 0;
                packed_bits = 0;
            }
        }
    }
    if (column) {
        const std::size_t slot =
            static_cast<std::size_t>(tile) * kClusterSize + lane;
        if (lane >= column)
            out.j[slot] = -1;
        out.masks[slot] = packed_bits;
        if (lane == 0)
            out.ci[tile] = ci;
    }
}

#ifdef ATV_GPU_HIP
__global__ void clear_packed_valid(int* valid ATV_REBUILD_GATE_PARAM) {
    ATV_REBUILD_GATE_RETURN;
    *valid = 0;
}

#endif

} // namespace

std::size_t internal::packed_tiles_scan_bytes(int num_clusters) {
    std::size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes, static_cast<const int*>(nullptr),
        static_cast<int*>(nullptr), num_clusters + 1));
    return bytes;
}

void internal::pack_tiles(const PairList& source,
                          const PackedTileWorkspace& work, ForceFault* fault,
                          cudaStream_t stream ATV_REBUILD_GATE_PARAM) {
    if (work.valid != nullptr) {
#ifdef ATV_GPU_HIP
        if (rebuild_gate != nullptr)
            clear_packed_valid<<<1, 1, 0, stream>>>(work.valid, rebuild_gate);
        else
#endif
            ATV_CUDA_CHECK(cudaMemsetAsync(work.valid, 0, sizeof(int), stream));
    }
    count_packed_tiles<<<(source.num_clusters + kClustersPerBlock)
                             / kClustersPerBlock,
                         kPackBlock, 0, stream>>>(
        source, work.counts, work.valid ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
#ifdef ATV_GPU_HIP
    if (rebuild_gate != nullptr) {
        md::nlist::gated_exclusive_sum<kDefaultBlock>
            <<<1, kDefaultBlock, 0, stream>>>(work.counts, work.offsets,
                                              source.num_clusters + 1,
                                              rebuild_gate);
        ATV_CUDA_CHECK(cudaGetLastError());
    } else {
#endif
        std::size_t bytes = work.scan_bytes;
        ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            work.scan_temp, bytes, work.counts, work.offsets,
            source.num_clusters + 1, stream));
#ifdef ATV_GPU_HIP
    }
#endif
    if (source.num_clusters > 0) {
        fill_packed_tiles<<<(source.num_clusters + kClustersPerBlock - 1)
                                / kClustersPerBlock,
                            kPackBlock, 0, stream>>>(
            source, work, fault ATV_REBUILD_GATE_ARG);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ATV::cuda
