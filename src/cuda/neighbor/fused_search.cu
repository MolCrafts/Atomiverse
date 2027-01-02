/// @file cuda/neighbor/fused_search.cu
/// @brief Rebuild-time CSR masks and exclusion baking, and the per-step skin
///        gate that decides a rebuild on the device.

#include "nlist_impl.cuh"
#include "triclinic.cuh"

#include "atomiverse/core/neighbor_check.h"

#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ATV::cuda::md::nlist
{

namespace
{
// Device-wide publication ids survive provider replacement and allocator
// address reuse. Zero denotes a list whose masks have not been built.
__device__ unsigned long long g_mask_generation = 0;

// ---------------------------------------------------------------------------
// CSR interaction masks at SEARCH radius (rc+skin) — production path. Geometry
// assigns one warp per CSR tile; exclusion baking then clears exception bits in
// the existing multi-word masks.
// ---------------------------------------------------------------------------
// One thread per cluster slot owns that slot's mask rows. It looks up the tile
// and bit of each excluded partner (a CSR row lists its clusters in ascending
// order), so the cost follows the exclusions rather than the pairs.
__global__ void bake_csr_exclusions_k(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                      const int* __restrict__ original_index, const int* __restrict__ atom_slot,
                                      int num_rows, const int* __restrict__ live_atoms, int num_clusters,
                                      const int* __restrict__ offsets, const int* __restrict__ partners,
                                      uint64_t* __restrict__ masks ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int ci = slot / kClusterSize;
    const int si = slot % kClusterSize;
    if (ci >= num_clusters)
        return;
    const int begin = row_ptr[ci];
    const int end = row_ptr[ci + 1];
    const int ai = original_index[slot];
    if (ai < 0)
    {
        for (int p = begin; p < end; ++p)
            mask_set_jbits(masks, p, si, 0);
        return;
    }
    auto keep = [&](int p, std::uint32_t bits) { mask_set_jbits(masks, p, si, mask_jbits(masks, p, si) & bits); };
    // The pad slots are the tail of the last live cluster (clusters past it
    // are all pads and join no CSR row).
    const int num_atoms = live_atoms != nullptr ? min(num_rows, *live_atoms) : num_rows;
    const int live = num_atoms % kClusterSize;
    const int last_live = (num_atoms + kClusterSize - 1) / kClusterSize - 1;
    if (live != 0 && end > begin && col_idx[end - 1] == last_live)
        keep(end - 1, warp::lane_bit(live) - 1);
    for (int e = offsets[ai]; e < offsets[ai + 1]; ++e)
    {
        const int aj = partners[e];
        if (aj < 0 || aj >= num_atoms)
            continue;
        const int cj = atom_slot[aj] / kClusterSize;
        const int p = static_cast<int>(thrust::lower_bound(thrust::seq, col_idx + begin, col_idx + end, cj) - col_idx);
        if (p < end && col_idx[p] == cj)
            keep(p, ~warp::lane_bit(atom_slot[aj] % kClusterSize));
    }
}
} // namespace

bool launch_bake_csr_exclusions(const int* row_ptr, const int* col_idx, const int* original_index, const int* atom_slot,
                                int num_atoms, const int* live_atoms, int num_clusters, const int* excl_offsets,
                                const int* excl_partners, double special_scale, uint64_t* masks,
                                cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (excl_offsets == nullptr || special_scale != 0.0)
        return false;
    if (num_clusters > 0)
    {
        const int grid = ATV::cuda::grid_size(num_clusters * kClusterSize);
        bake_csr_exclusions_k<<<grid, ATV::cuda::kDefaultBlock, 0, stream>>>(
            row_ptr, col_idx, original_index, atom_slot, num_atoms, live_atoms, num_clusters, excl_offsets,
            excl_partners, masks ATV_REBUILD_GATE_ARG);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

namespace
{
enum class Imaging
{
    Zero,
    Shared,
    Pairwise,
    General
};

template <Imaging Mode, typename T>
__device__ __forceinline__ std::uint32_t mask_row(T xi, T yi, T zi, T xj, T yj, T zj, T search_sq,
                                                  const BoxGeometry<T>& box, int image)
{
    T sx = 0, sy = 0, sz = 0;
    if constexpr (Mode == Imaging::Shared)
    {
        sx = box.cell[0] * T((image & 3) - 1);
        sy = box.cell[4] * T(((image >> 2) & 3) - 1);
        sz = box.cell[8] * T((image >> 4) - 1);
    }
    std::uint32_t bits = 0;
    constexpr int kUnroll = Mode == Imaging::Zero || Mode == Imaging::Shared ? kClusterSize : 4;
#pragma unroll kUnroll
    for (int j = 0; j < kClusterSize; ++j)
    {
        T dx = warp::shuffle(xj, j) - xi;
        T dy = warp::shuffle(yj, j) - yi;
        T dz = warp::shuffle(zj, j) - zi;
        if constexpr (Mode == Imaging::Shared)
        {
            // Subtract only after forming the displacement, just as in
            // the per-pair path. Each shift is exactly 0 or +/- one edge.
            dx -= sx;
            dy -= sy;
            dz -= sz;
        }
        else if constexpr (Mode == Imaging::Pairwise)
        {
            dx -= box.cell[0] * nearbyint(dx * box.inv_l[0]);
            dy -= box.cell[4] * nearbyint(dy * box.inv_l[1]);
            dz -= box.cell[8] * nearbyint(dz * box.inv_l[2]);
        }
        else if constexpr (Mode == Imaging::General)
        {
            box.min_image(dx, dy, dz);
        }
        const T r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < search_sq)
            bits |= warp::lane_bit(j);
    }
    return bits;
}

// A warp owns one CSR tile. The live entry count is read on the device and the
// grid strides over it, so a rebuild never reports its size to the host.
template <bool Ortho, bool ShareImages, typename T>
__global__ __launch_bounds__(128) void compute_csr_masks_k(
    const pos_t* __restrict__ cluster_x, const pos_t* __restrict__ cluster_y, const pos_t* __restrict__ cluster_z,
    const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const int* __restrict__ owner,
    const int* __restrict__ original_index, const Control* image_control, int num_clusters, T search_sq,
    cuda::Box box_arg, uint64_t* __restrict__ masks ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const auto box = box_arg.current().as<T>();
    const int warps_per_block = blockDim.x / kClusterSize;
    const int lane = threadIdx.x % kClusterSize;
    const unsigned num_pairs = max(0, row_ptr[num_clusters]);
    const auto* images = ShareImages ? image_control->mask_images : nullptr;
    // Uniform within the warp; no block collective follows.
    for (unsigned p = blockIdx.x * warps_per_block + threadIdx.x / kClusterSize; p < num_pairs;
         p += gridDim.x * warps_per_block)
    {
        const int ci = owner[p];
        const int cj = col_idx[p];
        const T xi = cluster_x[ci * kClusterSize + lane];
        const T yi = cluster_y[ci * kClusterSize + lane];
        const T zi = cluster_z[ci * kClusterSize + lane];
        // Coalesced J-block loads are reused through warp exchange for all 32
        // rows; no warp serializes the remaining tiles in the same CSR row.
        const T xj = cluster_x[cj * kClusterSize + lane];
        const T yj = cluster_y[cj * kClusterSize + lane];
        const T zj = cluster_z[cj * kClusterSize + lane];
        std::uint32_t bits;
        if constexpr (ShareImages)
        {
            const int image = images ? images[p] : kPairwiseImage;
            if (image == kZeroImage)
                bits = mask_row<Imaging::Zero>(xi, yi, zi, xj, yj, zj, search_sq, box, image);
            else if (image != kPairwiseImage)
                bits = mask_row<Imaging::Shared>(xi, yi, zi, xj, yj, zj, search_sq, box, image);
            else
                bits = mask_row<Imaging::Pairwise>(xi, yi, zi, xj, yj, zj, search_sq, box, image);
        }
        else
        {
            constexpr auto mode = Ortho ? Imaging::Pairwise : Imaging::General;
            bits = mask_row<mode>(xi, yi, zi, xj, yj, zj, search_sq, box, 0);
        }
        // Coincident sites can interact. Reject padding by slot identity.
        bits &= warp::ballot(original_index[cj * kClusterSize + lane] >= 0);
        if (original_index[ci * kClusterSize + lane] < 0)
            bits = 0;
        if (ci == cj)
            bits &= ~warp::lane_bit(lane);
        mask_set_jbits(masks, p, lane, bits);
    }
}
} // namespace

template <typename T>
void launch_compute_csr_masks(const pos_t* cluster_x, const pos_t* cluster_y, const pos_t* cluster_z,
                              const int* row_ptr, const int* col_idx, const int* owner, const int* original_index,
                              const Control* image_control, int num_clusters, int tiles, T search_sq, cuda::Box box,
                              uint64_t* masks, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (num_clusters <= 0 || tiles <= 0)
        return;
    constexpr int threads = 128;
    constexpr int tiles_per_block = threads / kClusterSize;
    int grid = 1 + (tiles - 1) / tiles_per_block;
#ifdef ATV_GPU_HIP
    // The mask kernel already strides over the live entries. Keep the
    // early-exit dispatch bounded independently of the pair reserve.
    if (rebuild_gate != nullptr)
        grid = std::min(grid, 4096);
#endif
    if (box.ortho && image_control)
    {
        compute_csr_masks_k<true, true, T>
            <<<grid, threads, 0, stream>>>(cluster_x, cluster_y, cluster_z, row_ptr, col_idx, owner, original_index,
                                           image_control, num_clusters, search_sq, box, masks ATV_REBUILD_GATE_ARG);
    }
    else if (box.ortho)
    {
        compute_csr_masks_k<true, false, T>
            <<<grid, threads, 0, stream>>>(cluster_x, cluster_y, cluster_z, row_ptr, col_idx, owner, original_index,
                                           nullptr, num_clusters, search_sq, box, masks ATV_REBUILD_GATE_ARG);
    }
    else
    {
        compute_csr_masks_k<false, false, T>
            <<<grid, threads, 0, stream>>>(cluster_x, cluster_y, cluster_z, row_ptr, col_idx, owner, original_index,
                                           nullptr, num_clusters, search_sq, box, masks ATV_REBUILD_GATE_ARG);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Skin gate: current periodic motion against the rebuild reference, decided
// on the device. Blocks fold their verdict into `control->motion`; the last
// block (ticket counter) consumes motion and the forced flag, publishes the
// decision and selects the conditional rebuild body. No host read.
//
// A box change shrinks the trigger by the motion of the cell corners, so a
// changing cell does not rebuild on every step.
// ---------------------------------------------------------------------------
// The trigger is computed once per block in FP64 from the FP64 cells; the
// motion test runs on the primary coordinates against a cell narrowed once
// to the scratch type.
template <typename T>
constexpr T kInfinity = std::numeric_limits<T>::infinity();
template <typename T>
constexpr T kEpsilon = std::numeric_limits<T>::epsilon();

namespace
{
// Whether one periodic copy serves the whole cluster, from one cluster's live
// coordinates (one warp = one cluster; every lane participates, pad lanes as
// `live = false`). A reused Hilbert cluster then needs no assumption about its
// motion within the skin; wide clusters keep the per-pair minimum image.
template <typename T>
__device__ __forceinline__ void publish_cluster_image(bool live, T x, T y, T z, const BoxGeometry<T>& box, T cutoff,
                                                      ClusterImage* images, int ci)
{
    auto subgroup = warp::subgroup();
    constexpr T inf = kInfinity<T>;
    constexpr T eps = kEpsilon<T>;
    ClusterImage image{};
    if (box.ortho)
    {
        // Take every atom next to one of them: an atom that crossed the edge
        // of the cell since the sort is still close to the others.
        const warp::SubgroupMask lanes = warp::ballot(live);
        const int lead = lanes ? warp::first_set(lanes) - 1 : 0;
        T position[3] = {x, y, z};
        bool single = true;
#pragma unroll
        for (int d = 0; d < 3; ++d)
        {
            const T at = warp::shuffle(position[d], lead);
            position[d] -= T(box.cell[4 * d]) * nearbyint((position[d] - at) * T(box.inv_l[d]));
            const T lo = warp::reduce(subgroup, live ? position[d] : inf, warp::Min<T>{});
            const T hi = warp::reduce(subgroup, live ? position[d] : -inf, warp::Max<T>{});
            const T length = T(box.cell[4 * d]);
            const T halfwidth = (hi - lo) * T(0.5);
            const T margin = T(32) * eps * (fabs(lo) + fabs(hi) + fabs(length) + cutoff);
            // Every cutoff neighbour then lies strictly inside the half cell
            // centred here. Warp-uniform, including pad lanes.
            single = single && halfwidth + cutoff + margin < length * T(0.5);
            image.center[d] = force_t(lo + halfwidth);
        }
        image.single = single ? 1 : 0;
    }
    if (warp::lane() == 0)
        images[ci] = image;
}

// Whether the coming rebuild sorts the atoms. Atoms that keep their places
// while they diffuse make the clusters wider, and the pair kernels then take
// longer than right after a sort. Sorting again costs least in total when
// that loss has added up to the time of one sort.
__device__ bool order_is_spent(Control& control, float sort_time, int num_rows, const int* live_atoms)
{
    if (control.sorted)
    {
        control.shortest_time = control.step_time;
        control.lost_time = 0;
        control.sorted = 0;
    }
    else
    {
        // The reference follows a list that became shorter for another
        // reason, such as a cell that grows.
        control.shortest_time = fminf(control.shortest_time, control.step_time);
        control.lost_time += control.step_time - control.shortest_time;
    }
    const int rows = live_atoms != nullptr ? min(num_rows, *live_atoms) : num_rows;
    return !(control.step_time > 0) || !(control.lost_time < sort_time) || rows != control.sorted_rows;
}

// One thread per cluster slot: read the slot's atom once, publish it as the
// live cluster position and fold it into its cluster's image. With `Gate`
// the same read drives the skin test against the slot-ordered reference of the
// last rebuild — every block reduces "an atom moved more than its part of the
// skin less half the motion of the cell (`core/neighbor_check.h`; a cell
// change that alone consumes the skin rebuilds)" and the last block sets the
// conditional rebuild handle. The motion of the cell is computed once per
// block in FP64 from the FP64 cells; the motion test runs on the primary
// coordinates against a cell narrowed once to the scratch type.
template <typename T, bool Gate>
__global__ void skin_gate_k(ClusterSlots slots, const pos_t* __restrict__ pos_x, const pos_t* __restrict__ pos_y,
                            const pos_t* __restrict__ pos_z, double skin, Box box_arg, const Box* reference_box,
                            Control* control, SkinGateHandle handle ATV_REBUILD_GATE_PARAM)
{
    if constexpr (Gate)
    {
        if (slots.enabled && !*slots.enabled)
        {
            if (blockIdx.x == 0 && threadIdx.x == 0)
            {
#ifdef ATV_GPU_HIP
                control->rebuilt = 0;
                control->sort = 0;
#else
                cudaGraphSetConditional(handle, 0u);
#endif
            }
            return;
        }
    }
#ifdef ATV_GPU_HIP
    if constexpr (!Gate)
    {
        ATV_REBUILD_GATE_RETURN;
    }
#endif
    const Box geom = box_arg.current();
    const auto box = geom.as<T>();
    if (slots.box && blockIdx.x == 0 && threadIdx.x == 0)
        *slots.box = geom.as<force_t>();
    __shared__ T cell_motion; // Taken from the buffer of each atom; negative: the cell alone rebuilds.
    if constexpr (Gate)
    {
        if (threadIdx.x == 0)
        {
            const double trigger_sq =
                reference_box ? ATV::md::skin_trigger_sq(reference_box->cell, geom.cell, skin) : 0.25 * skin * skin;
            cell_motion = trigger_sq < 0 ? T(-1) : static_cast<T>(::fmax(0.0, 0.5 * skin - ::sqrt(trigger_sq)));
        }
        __syncthreads();
    }
    const int num_slots = slots.num_slots;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = k < num_slots ? slots.orig_index[k] : -1;
    T x = 0;
    T y = 0;
    T z = 0;
    if (a >= 0)
    {
        x = pos_x[a];
        y = pos_y[a];
        z = pos_z[a];
        slots.cl_x[k] = pos_t(x);
        slots.cl_y[k] = pos_t(y);
        slots.cl_z[k] = pos_t(z);
    }
    if (slots.site && k < num_slots)
        store_site(slots.site + k, {pos_t(x), pos_t(y), pos_t(z), a});
    // Slots are whole clusters and blocks whole warps: a warp is either a
    // full cluster or entirely past the end.
    if (k - static_cast<int>(threadIdx.x % kClusterSize) < num_slots)
        publish_cluster_image<T>(a >= 0, x, y, z, box, T(slots.image_cut), slots.images, k / kClusterSize);
    if constexpr (Gate)
    {
        bool moved = cell_motion < 0;
        if (a >= 0 && !moved)
        {
            T dx = x - slots.ref_x[k];
            T dy = y - slots.ref_y[k];
            T dz = z - slots.ref_z[k];
            box.min_image(dx, dy, dz);
            const T rest = (slots.buffer ? T(slots.buffer[k]) : T(0.5 * skin)) - cell_motion;
            moved = rest < 0 || dx * dx + dy * dy + dz * dz > rest * rest;
        }
        const int count = __syncthreads_count(moved);
        if (threadIdx.x != 0)
            return;
        if (count != 0)
            atomicOr(&control->motion, 1);
        __threadfence();
        // atomicInc wraps to zero on the last ticket, re-arming the next step.
        if (atomicInc(&control->done, gridDim.x - 1) != gridDim.x - 1)
            return;
        const int ago = ++control->ago;
        const bool due = ago >= slots.cadence.delay && ago % slots.cadence.every == 0;
        const bool motion = atomicExch(&control->motion, 0) != 0;
        const bool forced = atomicExch(&control->force, 0) != 0;
        const bool rebuild = forced || (due && (motion || !slots.cadence.check));
        const bool spent = order_is_spent(*control, slots.sort_time, slots.num_rows, slots.live_atoms);
        control->rebuilt = rebuild;
        control->forced = forced;
        control->sort = rebuild && (forced || spent);
        if (rebuild)
        {
            control->ago = 0;
            ++control->rebuilds;
            control->generation = atomicAdd(&g_mask_generation, 1ULL) + 1ULL;
        }
#ifndef ATV_GPU_HIP
        cudaGraphSetConditional(handle, rebuild ? 1u : 0u);
#endif
    }
}
} // namespace

#ifdef ATV_GPU_HIP
void launch_hip_skin_gate(const ClusterSlots& slots, const pos_t* x, const pos_t* y, const pos_t* z, double skin,
                          Box box, const Box* reference_box, Control* control, cudaStream_t stream)
{
    constexpr int block = kDefaultBlock;
    const int grid = grid_size(slots.num_slots, block);
    skin_gate_k<force_t, true>
        <<<grid, block, 0, stream>>>(slots, x, y, z, skin, box, reference_box, control, {}, nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}
#endif

#ifndef ATV_GPU_HIP
template <typename T>
void launch_skin_gate(const ClusterSlots& slots, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z,
                      double skin, Box box, const Box* reference_box, Control* control,
                      cudaGraphConditionalHandle handle, cudaStream_t stream)
{
    const int grid = ATV::cuda::grid_size(std::max(slots.num_slots, 1), 256);
    skin_gate_k<T, true>
        <<<grid, 256, 0, stream>>>(slots, pos_x, pos_y, pos_z, skin, box, reference_box, control, handle);
    ATV_CUDA_CHECK(cudaGetLastError());
}
#endif

template <typename T>
void launch_refresh_clusters(const ClusterSlots& slots, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z,
                             Box box, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (slots.num_slots <= 0)
        return;
    const int grid = ATV::cuda::grid_size(slots.num_slots, 256);
    skin_gate_k<T, false>
        <<<grid, 256, 0, stream>>>(slots, pos_x, pos_y, pos_z, 0.0, box, nullptr, nullptr, {} ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
}

namespace
{
__global__ void publish_generation_k(Control* control)
{
    control->rebuilt = 1;
    ++control->rebuilds;
    control->generation = atomicAdd(&g_mask_generation, 1ULL) + 1ULL;
}
} // namespace

void launch_publish_generation(Control* control, cudaStream_t stream)
{
    publish_generation_k<<<1, 1, 0, stream>>>(control);
    ATV_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Snapshot the rebuilt slot positions into ref_{x,y,z}
// ---------------------------------------------------------------------------

#ifdef ATV_GPU_HIP
__global__ void snapshot_ref_slots_k(const pos_t* x, const pos_t* y, const pos_t* z, pos_t* ref_x, pos_t* ref_y,
                                     pos_t* ref_z, int count ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        ref_x[i] = x[i];
        ref_y[i] = y[i];
        ref_z[i] = z[i];
    }
}
#endif

void launch_snapshot_ref_slots(const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z, pos_t* ref_x, pos_t* ref_y,
                               pos_t* ref_z, int num_atoms, cudaStream_t stream ATV_REBUILD_GATE_PARAM)
{
    if (num_atoms == 0)
        return;
#ifdef ATV_GPU_HIP
    snapshot_ref_slots_k<<<grid_size(num_atoms), kDefaultBlock, 0, stream>>>(pos_x, pos_y, pos_z, ref_x, ref_y, ref_z,
                                                                             num_atoms ATV_REBUILD_GATE_ARG);
    ATV_CUDA_CHECK(cudaGetLastError());
#else
    const std::size_t bytes = static_cast<std::size_t>(num_atoms) * sizeof(pos_t);
    ATV_CUDA_CHECK(cudaMemcpyAsync(ref_x, pos_x, bytes, cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ref_y, pos_y, bytes, cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(ref_z, pos_z, bytes, cudaMemcpyDeviceToDevice, stream));
#endif
}

// ── Forced template instantiations ───────────────────────────────────
// Instantiate each launcher template over the force-path scratch type
// (the only argument the call sites use). Address-of ODR-uses the
// template, so the compiler-deduced signature is instantiated without
// a hand-written parameter list that could drift out of sync.
namespace
{
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_compute_csr_masks =
    reinterpret_cast<const void*>(&launch_compute_csr_masks<force_t>);
#ifndef ATV_GPU_HIP
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_skin_gate = reinterpret_cast<const void*>(&launch_skin_gate<force_t>);
#endif
ATV_NLIST_KEEP_INSTANTIATION
[[maybe_unused]] const void* _inst_launch_refresh_clusters =
    reinterpret_cast<const void*>(&launch_refresh_clusters<force_t>);
} // namespace

} // namespace ATV::cuda::md::nlist
