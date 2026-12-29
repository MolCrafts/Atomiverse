/// @file cuda/communication/multi_gpu_halo.cu
/// @brief MultiGpu ghosts: the halo plans, their build, the forward copy of
///        positions and the reverse copy of forces.

#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "internal/multi_gpu_rows.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::md
{
using namespace internal; // multi_gpu_rows.cuh

namespace
{
__global__ void reset_ghosts_k(int* c) { c[kAll] = c[kOwned]; }

__global__ void snapshot_send_k(int* c, int axis) { c[kSend + axis] = c[kAll]; }

// Halo build, src side: pack min(selected, rows) rows; header = that count.
__global__ void halo_pack_build_k(char* blob, std::size_t ox, std::size_t oy, std::size_t oz, std::size_t otag,
                                  std::size_t otype, const int* idx, const int* selected, int rows, const pos_t* x,
                                  const pos_t* y, const pos_t* z, const std::int64_t* tag, const int* type,
                                  ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int sel = *selected;
    const int live = min(sel, rows);
    if (k == 0)
    {
        *reinterpret_cast<int*>(blob) = live;
        if (sel > rows)
            raise_reserve_fault(fault, sel);
    }
    if (k >= live)
        return;
    const int i = idx[k];
    reinterpret_cast<pos_t*>(blob + ox)[k] = x[i];
    reinterpret_cast<pos_t*>(blob + oy)[k] = y[i];
    reinterpret_cast<pos_t*>(blob + oz)[k] = z[i];
    reinterpret_cast<std::int64_t*>(blob + otag)[k] = tag[i];
    reinterpret_cast<int*>(blob + otype)[k] = type[i];
}

// Halo build, dst side: append the received rows after the current ghosts.
__global__ void halo_land_k(int* c, int* landed, const char* blob, int capacity, ForceFault* fault)
{
    const int base = c[kAll];
    int rows = header_rows(blob);
    if (base + rows > capacity)
    {
        raise_reserve_fault(fault, static_cast<long long>(base) + rows);
        rows = max(0, capacity - base);
    }
    landed[0] = base;
    landed[1] = rows;
    c[kAll] = base + rows;
}

__global__ void halo_unpack_build_k(const char* blob, std::size_t ox, std::size_t oy, std::size_t oz, std::size_t otag,
                                    std::size_t otype, const int* landed, pos_t* x, pos_t* y, pos_t* z,
                                    std::int64_t* tag, int* type)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= landed[1])
        return;
    const int row = landed[0] + k;
    x[row] = reinterpret_cast<const pos_t*>(blob + ox)[k];
    y[row] = reinterpret_cast<const pos_t*>(blob + oy)[k];
    z[row] = reinterpret_cast<const pos_t*>(blob + oz)[k];
    tag[row] = reinterpret_cast<const std::int64_t*>(blob + otag)[k];
    type[row] = reinterpret_cast<const int*>(blob + otype)[k];
}

// Forward (per step): positions of the recorded rows.
__global__ void halo_pack_positions_k(char* blob, std::size_t ox, std::size_t oy, std::size_t oz, const int* idx,
                                      const int* selected, int rows, const pos_t* x, const pos_t* y, const pos_t* z)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= min(*selected, rows))
        return;
    const int i = idx[k];
    reinterpret_cast<pos_t*>(blob + ox)[k] = x[i];
    reinterpret_cast<pos_t*>(blob + oy)[k] = y[i];
    reinterpret_cast<pos_t*>(blob + oz)[k] = z[i];
}

__global__ void halo_unpack_positions_k(const char* blob, std::size_t ox, std::size_t oy, std::size_t oz,
                                        const int* landed, pos_t* x, pos_t* y, pos_t* z)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= landed[1])
        return;
    const int row = landed[0] + k;
    x[row] = reinterpret_cast<const pos_t*>(blob + ox)[k];
    y[row] = reinterpret_cast<const pos_t*>(blob + oy)[k];
    z[row] = reinterpret_cast<const pos_t*>(blob + oz)[k];
}

// Reverse: the dst's ghost-row forces travel back to their source rows.
__global__ void halo_pack_forces_k(char* blob, std::size_t ofx, std::size_t ofy, std::size_t ofz, const int* landed,
                                   const fixed_t* fx, const fixed_t* fy, const fixed_t* fz)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= landed[1])
        return;
    const int row = landed[0] + k;
    reinterpret_cast<fixed_t*>(blob + ofx)[k] = fx[row];
    reinterpret_cast<fixed_t*>(blob + ofy)[k] = fy[row];
    reinterpret_cast<fixed_t*>(blob + ofz)[k] = fz[row];
}

// Integer sums are exact and order-independent; a wrapping sum raises the
// owning frame's fault.
__global__ void halo_add_forces_k(const char* blob, std::size_t ofx, std::size_t ofy, std::size_t ofz, const int* idx,
                                  const int* selected, int rows, fixed_t* fx, fixed_t* fy, fixed_t* fz,
                                  ForceFault* fault)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= min(*selected, rows))
        return;
    const int i = idx[k];
    add_fixed(fx, i, reinterpret_cast<const fixed_t*>(blob + ofx)[k], fault);
    add_fixed(fy, i, reinterpret_cast<const fixed_t*>(blob + ofy)[k], fault);
    add_fixed(fz, i, reinterpret_cast<const fixed_t*>(blob + ofz)[k], fault);
}

} // namespace

void MultiGpu::destroy_halo_plan()
{
    for (auto& p : halo_plan_)
    {
        dm_.set_device(p.src);
        cudaStreamSynchronize(stream_(p.src));
        cudaFree(p.idx);
        cudaFree(p.selected);
        cudaFree(p.blob_src);
        if (p.forward_copied)
            cudaEventDestroy(p.forward_copied);
        if (p.src_free)
            cudaEventDestroy(p.src_free);
        dm_.set_device(p.dst);
        cudaStreamSynchronize(stream_(p.dst));
        cudaFree(p.landed);
        cudaFree(p.blob_dst);
        if (p.reverse_copied)
            cudaEventDestroy(p.reverse_copied);
        if (p.dst_free)
            cudaEventDestroy(p.dst_free);
    }
    halo_plan_.clear();
}

void MultiGpu::create_halo_plans_(const std::vector<int>& rows)
{
    destroy_halo_plan();
    const int N = count();
    // The plans in cascade order: x, then y, then z; within an axis by
    // source, then low before high face. When the low and high
    // face-neighbors are the SAME GPU (dims == 2), one send (mode 2) serves
    // both faces; a periodic self-neighbor (dims == 1) sends nothing.
    for (int axis = 0; axis < 3; ++axis)
    {
        for (int src = 0; src < N; ++src)
        {
            const int dlo = grid_->face_neighbor(src, 2 * axis);
            const int dhi = grid_->face_neighbor(src, 2 * axis + 1);
            auto add = [&](int dst, int mode) {
                HaloPlan p;
                p.src = src;
                p.dst = dst;
                p.axis = axis;
                p.mode = mode;
                halo_plan_.push_back(p);
            };
            if (dlo != src && dlo == dhi)
            {
                add(dlo, 2);
            }
            else
            {
                if (dlo != src)
                    add(dlo, 0);
                if (dhi != src)
                    add(dhi, 1);
            }
        }
    }
    if (rows.size() != halo_plan_.size())
        throw std::logic_error("MultiGpu: one reserve per halo plan");
    for (std::size_t k = 0; k < halo_plan_.size(); ++k)
    {
        auto& p = halo_plan_[k];
        auto& L = p.layout;
        const auto R = static_cast<std::size_t>(rows[k]);
        L.rows = rows[k];
        L.x = kHeaderBytes;
        L.y = L.x + align_segment(R * sizeof(pos_t));
        L.z = L.y + align_segment(R * sizeof(pos_t));
        L.forward_bytes = L.z + R * sizeof(pos_t);
        L.tag = L.z + align_segment(R * sizeof(pos_t));
        L.type = L.tag + R * sizeof(std::int64_t);
        L.build_bytes = L.type + R * sizeof(int);
        L.fx = kHeaderBytes;
        L.fy = L.fx + R * sizeof(fixed_t);
        L.fz = L.fy + R * sizeof(fixed_t);
        L.reverse_bytes = L.fz + R * sizeof(fixed_t);
        L.bytes = std::max(L.build_bytes, L.reverse_bytes);
        dm_.set_device(p.src);
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p.idx, frames_[p.src].capacity_ * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p.selected, sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(p.selected, 0, sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p.blob_src, L.bytes));
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&p.forward_copied, cudaEventDisableTiming));
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&p.src_free, cudaEventDisableTiming));
        dm_.set_device(p.dst);
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p.landed, 2 * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(p.landed, 0, 2 * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p.blob_dst, L.bytes));
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&p.reverse_copied, cudaEventDisableTiming));
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&p.dst_free, cudaEventDisableTiming));
    }
}

// Every buffer a remote copy writes is guarded by an event the owner records
// after its last read (`src_free` / `dst_free`), and every local read of a
// received buffer waits the event recorded after the copy (`forward_copied` /
// `reverse_copied`). Each device runs all of its work on its one stream, so
// stream order covers the rest (a y-axis selection after the x-axis landing
// on that device, the reverse cascade after the force kernels).
void MultiGpu::issue_build_halo_(double cutoff)
{
    const int N = count();
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        reset_ghosts_k<<<1, 1, 0, stream_(s)>>>(counts_[s]);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        // The sendable set of every subdomain: owned + prior-axis ghosts.
        for (int s = 0; s < N; ++s)
        {
            dm_.set_device(s);
            snapshot_send_k<<<1, 1, 0, stream_(s)>>>(counts_[s], axis);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        for (auto& p : halo_plan_)
        {
            if (p.axis != axis)
                continue;
            const auto& L = p.layout;
            auto& sf = frames_[p.src];
            auto& df = frames_[p.dst];
            auto* const ss = stream_(p.src);
            auto* const ds = stream_(p.dst);
            dm_.set_device(p.src);
            const auto& a = sf.atoms;
            const pos_t* coordinate = axis == 0 ? a.x : axis == 1 ? a.y : a.z;
            const NearFace near{
                coordinate, counts_[p.src] + kSend + axis, grid_->sublo(p.src)[axis], grid_->subhi(p.src)[axis], cutoff,
                p.mode};
            std::size_t bytes = scratch_bytes_[p.src];
            ATV_CUDA_CHECK(cub::DeviceSelect::If(scratch_[p.src], bytes, thrust::counting_iterator<int>(0), p.idx,
                                                 p.selected, sf.capacity_, near, ss));
            halo_pack_build_k<<<blocks_for(L.rows), kBlock, 0, ss>>>(p.blob_src, L.x, L.y, L.z, L.tag, L.type, p.idx,
                                                                     p.selected, L.rows, a.x, a.y, a.z, a.tag, a.type,
                                                                     sf.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ss, p.dst_free, 0));
            ATV_CUDA_CHECK(cudaMemcpyPeerAsync(p.blob_dst, dm_.device_id(p.dst), p.blob_src, dm_.device_id(p.src),
                                               L.build_bytes, ss));
            ATV_CUDA_CHECK(cudaEventRecord(p.forward_copied, ss));
            ATV_CUDA_CHECK(cudaEventRecord(p.src_free, ss));
            dm_.set_device(p.dst);
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ds, p.forward_copied, 0));
            halo_land_k<<<1, 1, 0, ds>>>(counts_[p.dst], p.landed, p.blob_dst, df.capacity_, df.force_fault);
            const auto& da = df.atoms;
            halo_unpack_build_k<<<blocks_for(L.rows), kBlock, 0, ds>>>(p.blob_dst, L.x, L.y, L.z, L.tag, L.type,
                                                                       p.landed, da.x, da.y, da.z, da.tag, da.type);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaEventRecord(p.dst_free, ds));
        }
    }
}

void MultiGpu::build_halo(double cutoff)
{
    const int N = count();
    if (N > 1 && (halo_plan_.empty() || cutoff > halo_cutoff_))
    {
        // Setup: size every transfer's reserve from the rows it moves now.
        // Measure with reserves as large as the destination, then keep
        // (1 + ghost_headroom) x the measured rows (at least 64).
        std::size_t plans = 0;
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int src = 0; src < N; ++src)
            {
                const int dlo = grid_->face_neighbor(src, 2 * axis);
                const int dhi = grid_->face_neighbor(src, 2 * axis + 1);
                plans += (dlo != src && dlo == dhi) ? 1 : static_cast<int>(dlo != src) + static_cast<int>(dhi != src);
            }
        }
        std::vector<int> rows(plans);
        {
            std::size_t k = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                for (int src = 0; src < N; ++src)
                {
                    const int dlo = grid_->face_neighbor(src, 2 * axis);
                    const int dhi = grid_->face_neighbor(src, 2 * axis + 1);
                    if (dlo != src && dlo == dhi)
                    {
                        rows[k++] = frames_[dlo].capacity_;
                    }
                    else
                    {
                        if (dlo != src)
                            rows[k++] = frames_[dlo].capacity_;
                        if (dhi != src)
                            rows[k++] = frames_[dhi].capacity_;
                    }
                }
            }
        }
        create_halo_plans_(rows);
        issue_build_halo_(cutoff);
        synchronize();
        for (int s = 0; s < N; ++s)
            cuda::throw_if_force_fault(frames_[s]); // subdomain overflow
        for (std::size_t k = 0; k < halo_plan_.size(); ++k)
        {
            const auto& p = halo_plan_[k];
            int moved = 0;
            dm_.set_device(p.src);
            ATV_CUDA_CHECK(cudaMemcpy(&moved, p.selected, sizeof(int), cudaMemcpyDeviceToHost));
            const auto want = static_cast<long long>(std::ceil(moved * (1.0 + ghost_headroom_)));
            rows[k] = static_cast<int>(std::min<long long>(frames_[p.dst].capacity_, std::max<long long>(64, want)));
        }
        create_halo_plans_(rows);
        halo_cutoff_ = cutoff;
    }
    issue_build_halo_(cutoff);
}

void MultiGpu::forward_comm()
{
    for (int axis = 0; axis < 3; ++axis)
    {
        for (auto& p : halo_plan_)
        {
            if (p.axis != axis)
                continue;
            const auto& L = p.layout;
            auto* const ss = stream_(p.src);
            auto* const ds = stream_(p.dst);
            dm_.set_device(p.src);
            const auto& a = frames_[p.src].atoms;
            halo_pack_positions_k<<<blocks_for(L.rows), kBlock, 0, ss>>>(p.blob_src, L.x, L.y, L.z, p.idx, p.selected,
                                                                         L.rows, a.x, a.y, a.z);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ss, p.dst_free, 0));
            ATV_CUDA_CHECK(cudaMemcpyPeerAsync(p.blob_dst, dm_.device_id(p.dst), p.blob_src, dm_.device_id(p.src),
                                               L.forward_bytes, ss));
            ATV_CUDA_CHECK(cudaEventRecord(p.forward_copied, ss));
            ATV_CUDA_CHECK(cudaEventRecord(p.src_free, ss));
            dm_.set_device(p.dst);
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ds, p.forward_copied, 0));
            const auto& da = frames_[p.dst].atoms;
            halo_unpack_positions_k<<<blocks_for(L.rows), kBlock, 0, ds>>>(p.blob_dst, L.x, L.y, L.z, p.landed, da.x,
                                                                           da.y, da.z);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaEventRecord(p.dst_free, ds));
        }
    }
}

void MultiGpu::reverse_comm()
{
    // Reverse cascade: a ghost force lands on its forwarding row before that
    // row is itself packed one axis down (same device, same stream).
    for (int axis = 2; axis >= 0; --axis)
    {
        for (auto& p : halo_plan_)
        {
            if (p.axis != axis)
                continue;
            const auto& L = p.layout;
            auto* const ss = stream_(p.src);
            auto* const ds = stream_(p.dst);
            dm_.set_device(p.dst);
            const auto& da = frames_[p.dst].atoms;
            halo_pack_forces_k<<<blocks_for(L.rows), kBlock, 0, ds>>>(p.blob_dst, L.fx, L.fy, L.fz, p.landed, da.fx,
                                                                      da.fy, da.fz);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ds, p.src_free, 0));
            ATV_CUDA_CHECK(cudaMemcpyPeerAsync(p.blob_src, dm_.device_id(p.src), p.blob_dst, dm_.device_id(p.dst),
                                               L.reverse_bytes, ds));
            ATV_CUDA_CHECK(cudaEventRecord(p.reverse_copied, ds));
            ATV_CUDA_CHECK(cudaEventRecord(p.dst_free, ds));
            dm_.set_device(p.src);
            ATV_CUDA_CHECK(cudaStreamWaitEvent(ss, p.reverse_copied, 0));
            auto& sf = frames_[p.src];
            halo_add_forces_k<<<blocks_for(L.rows), kBlock, 0, ss>>>(p.blob_src, L.fx, L.fy, L.fz, p.idx, p.selected,
                                                                     L.rows, sf.atoms.fx, sf.atoms.fy, sf.atoms.fz,
                                                                     sf.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
            ATV_CUDA_CHECK(cudaEventRecord(p.src_free, ss));
        }
    }
}

} // namespace ATV::cuda::md
