/// @file cuda/communication/multi_gpu_migration.cu
/// @brief MultiGpu migration: atoms that cross a subdomain boundary change
///        their owner.

#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "internal/multi_gpu_rows.cuh"

#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <cstdint>

namespace ATV::cuda::md
{
using namespace internal; // multi_gpu_rows.cuh

namespace
{
// Owner slot of a position under the global 3D decomposition (device-side
// mirror of SpatialGrid::owner_of: wrap into [0,L), bin per axis, x-fastest).
__device__ inline int dev_owner(double x, double y, double z, int d0, int d1, int d2, double Lx, double Ly, double Lz)
{
    double c[3] = {x, y, z};
    double L[3] = {Lx, Ly, Lz};
    int dims[3] = {d0, d1, d2};
    int ci[3];
    for (int d = 0; d < 3; ++d)
    {
        double w = c[d] - floor(c[d] / L[d]) * L[d]; // wrap to [0,L)
        int k = static_cast<int>(w * dims[d] / L[d]);
        if (k >= dims[d])
            k = dims[d] - 1;
        k = max(k, 0);
        ci[d] = k;
    }
    return (ci[2] * dims[1] + ci[1]) * dims[0] + ci[0];
}

// Owner of every owned row (primary coordinate, the value the halo selection
// bins against, so owner and ghost sets stay consistent); -1 past them.
__global__ void classify_owner_k(const pos_t* x, const pos_t* y, const pos_t* z, const int* c, int capacity, int d0,
                                 int d1, int d2, double Lx, double Ly, double Lz, int* owner)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity)
        return;
    owner[i] = i < c[kOwned] ? dev_owner(x[i], y[i], z[i], d0, d1, d2, Lx, Ly, Lz) : -1;
}

template <class T>
__device__ void pack_column(char* blob, std::size_t offset, const T* column, int width, int k, int row)
{
    if (column == nullptr || width <= 0)
        return;
    T* segment = reinterpret_cast<T*>(blob + offset);
    for (int e = 0; e < width; ++e)
        segment[static_cast<std::size_t>(k) * width + e] = column[static_cast<std::size_t>(row) * width + e];
}
template <class T>
__device__ void unpack_column(const char* blob, std::size_t offset, T* column, int width, int k, int row)
{
    if (column == nullptr || width <= 0)
        return;
    const T* segment = reinterpret_cast<const T*>(blob + offset);
    for (int e = 0; e < width; ++e)
        column[static_cast<std::size_t>(row) * width + e] = segment[static_cast<std::size_t>(k) * width + e];
}
template <class T>
__device__ void move_row(T* column, int width, int to, int from)
{
    if (column == nullptr || width <= 0)
        return;
    for (int e = 0; e < width; ++e)
        column[static_cast<std::size_t>(to) * width + e] = column[static_cast<std::size_t>(from) * width + e];
}

// Pack min(selected, rows) leavers; header = that count.
__global__ void mig_pack_k(MigCols cols, MigLayout layout, char* blob, const int* idx, const int* selected,
                           ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int sel = *selected;
    const int live = min(sel, layout.rows);
    if (k == 0)
    {
        *reinterpret_cast<int*>(blob) = live;
        if (sel > layout.rows)
            raise_reserve_fault(fault, sel);
    }
    if (k >= live)
        return;
    const int row = idx[k];
#define ATV_MIG_PACK(i, p, w) pack_column(blob, layout.offset[i], p, w, k, row);
    ATV_MIG_COLUMNS(ATV_MIG_PACK, cols)
#undef ATV_MIG_PACK
}

// Rows that stay: owned minus every leaver.
__global__ void mig_keep_k(int* c, const int* selected, int slots, int self)
{
    int leave = 0;
    for (int d = 0; d < slots; ++d)
    {
        if (d != self)
            leave += selected[d];
    }
    c[kKeep] = c[kOwned] - leave;
}

// Fill each hole of the kept prefix with a keeper from the tail (the hole
// and filler counts are equal); `bound` caps the grid.
__global__ void mig_fill_holes_k(MigCols cols, const int* holes, const int* fillers, const int* n_holes)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= *n_holes)
        return;
    const int to = holes[k];
    const int from = fillers[k];
#define ATV_MIG_MOVE(i, p, w) move_row(p, w, to, from);
    ATV_MIG_COLUMNS(ATV_MIG_MOVE, cols)
#undef ATV_MIG_MOVE
}

__global__ void mig_compact_k(int* c)
{
    c[kOwned] = c[kKeep];
    c[kAll] = c[kKeep];
}

// Receiver: append one channel's rows after the owned rows.
__global__ void mig_land_k(int* c, int* landed, const char* blob, int capacity, ForceFault* fault)
{
    const int base = c[kOwned];
    int rows = header_rows(blob);
    if (base + rows > capacity)
    {
        raise_reserve_fault(fault, static_cast<long long>(base) + rows);
        rows = max(0, capacity - base);
    }
    landed[0] = base;
    landed[1] = rows;
    c[kOwned] = base + rows;
    c[kAll] = base + rows;
}

__global__ void mig_unpack_k(MigCols cols, MigLayout layout, const char* blob, const int* landed)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= landed[1])
        return;
    const int row = landed[0] + k;
#define ATV_MIG_UNPACK(i, p, w) unpack_column(blob, layout.offset[i], p, w, k, row);
    ATV_MIG_COLUMNS(ATV_MIG_UNPACK, cols)
#undef ATV_MIG_UNPACK
}

} // namespace

void MultiGpu::migrate()
{
    const int N = count();
    if (N < 2)
        return; // single GPU: every atom already owned here
    const auto dims = grid_->dims();
    const MigLayout layout = migration_layout(columns_of(frames_[0]), migrate_rows_);
    const thrust::counting_iterator<int> rows(0);
    // Source side, per subdomain: classify every owned row, pack each
    // destination's leavers into its channel (before compaction overwrites
    // them), copy, then fill the kept prefix's holes from the tail.
    for (int src = 0; src < N; ++src)
    {
        auto& F = frames_[src];
        const int cap = F.capacity_;
        auto* const st = stream_(src);
        const MigCols cols = columns_of(F);
        dm_.set_device(src);
        classify_owner_k<<<blocks_for(cap), kBlock, 0, st>>>(F.atoms.x, F.atoms.y, F.atoms.z, counts_[src], cap,
                                                             dims[0], dims[1], dims[2], box_L_[0], box_L_[1], box_L_[2],
                                                             owner_[src]);
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaMemsetAsync(mig_sel_[src], 0, N * sizeof(int), st));
        for (int dst = 0; dst < N; ++dst)
        {
            if (dst == src)
                continue;
            auto& ch = channel_[src][dst];
            std::size_t bytes = scratch_bytes_[src];
            ATV_CUDA_CHECK(cub::DeviceSelect::If(scratch_[src], bytes, rows, mig_idx_[src], mig_sel_[src] + dst, cap,
                                                 OwnerIs{owner_[src], dst}, st));
            mig_pack_k<<<blocks_for(layout.rows), kBlock, 0, st>>>(cols, layout, ch.send, mig_idx_[src],
                                                                   mig_sel_[src] + dst, F.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamWaitEvent(st, ch.free, 0));
            ATV_CUDA_CHECK(
                cudaMemcpyPeerAsync(ch.recv, dm_.device_id(dst), ch.send, dm_.device_id(src), layout.bytes, st));
            ATV_CUDA_CHECK(cudaEventRecord(ch.copied, st));
        }
        mig_keep_k<<<1, 1, 0, st>>>(counts_[src], mig_sel_[src], N, src);
        ATV_CUDA_CHECK(cudaGetLastError());
        int* holes = holes_[src];
        int* fillers = holes + cap;
        int* hole_counts = holes + 2 * static_cast<std::size_t>(cap);
        std::size_t bytes = scratch_bytes_[src];
        ATV_CUDA_CHECK(cub::DeviceSelect::If(scratch_[src], bytes, rows, holes, hole_counts, cap,
                                             HoleOf{owner_[src], counts_[src], src}, st));
        bytes = scratch_bytes_[src];
        ATV_CUDA_CHECK(cub::DeviceSelect::If(scratch_[src], bytes, rows, fillers, hole_counts + 1, cap,
                                             FillerOf{owner_[src], counts_[src], src}, st));
        // Holes never outnumber the leavers a channel set can carry unless a
        // channel overflowed (a fault that freezes the run).
        mig_fill_holes_k<<<blocks_for(static_cast<long long>(N - 1) * migrate_rows_), kBlock, 0, st>>>(
            cols, holes, fillers, hole_counts);
        mig_compact_k<<<1, 1, 0, st>>>(counts_[src]);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    // Receiver side: append each source's leavers in source order (ghosts
    // are dropped; build_halo rebuilds them).
    for (int dst = 0; dst < N; ++dst)
    {
        auto& F = frames_[dst];
        auto* const st = stream_(dst);
        const MigCols cols = columns_of(F);
        dm_.set_device(dst);
        for (int src = 0; src < N; ++src)
        {
            if (src == dst)
                continue;
            auto& ch = channel_[src][dst];
            ATV_CUDA_CHECK(cudaStreamWaitEvent(st, ch.copied, 0));
            mig_land_k<<<1, 1, 0, st>>>(counts_[dst], ch.landed, ch.recv, F.capacity_, F.force_fault);
            mig_unpack_k<<<blocks_for(layout.rows), kBlock, 0, st>>>(cols, layout, ch.recv, ch.landed);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaEventRecord(ch.free, st));
        }
    }
}

} // namespace ATV::cuda::md
