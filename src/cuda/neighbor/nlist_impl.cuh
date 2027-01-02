#pragma once

/// @file cuda/neighbor/nlist_impl.cuh
/// @brief Internal implementation class bridging public API and CUDA kernels.

#include "cluster_bounds.cuh"
#include "nlist_data.cuh"
#include "nlist_memory.cuh"
#include "rebuild_gate.cuh"
#include "triclinic.cuh"

#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Keep address-taken launcher instantiations in the HIP host object.
#ifdef ATV_GPU_HIP
#define ATV_NLIST_KEEP_INSTANTIATION [[gnu::used]]
#else
#define ATV_NLIST_KEEP_INSTANTIATION
#endif

namespace ATV::cuda::md::nlist
{

// Two bits per axis encode shifts -1, 0, 1 biased by one. Any other
// image or a tile spanning an image boundary needs the per-pair path.
inline constexpr std::uint8_t kZeroImage = 1 | (1 << 2) | (1 << 4);
inline constexpr std::uint8_t kPairwiseImage = 0xff;

/// @brief Manages all device memory and kernel orchestration.
///
/// Coordinate copies (cluster SoA, skin-check reference) keep the stored
/// coordinate type `pos_t`; bounds and other search scratch use `T`, the
/// force-path scratch type (`force_t`).
template <typename T>
struct NListBuffers
{
    // Hilbert sort temporaries
    DeviceVector<uint32_t> spatial_keys;
    DeviceVector<int> atom_indices;
    DeviceVector<uint32_t> spatial_sorted;
    DeviceVector<int> indices_sorted;
    DeviceVector<char> sort_temp;

    // Cluster SoA
    DeviceVector<pos_t> cluster_x, cluster_y, cluster_z;
    DeviceVector<int> original_index;
    DeviceVector<int> atom_slot; ///< Inverse of original_index, per atom.
    DeviceVector<int> cluster_count;

    // AABB
    DeviceVector<T> aabb_min_x, aabb_min_y, aabb_min_z;
    DeviceVector<T> aabb_max_x, aabb_max_y, aabb_max_z;
    // Six SoA bounds for groups of 32 consecutive Hilbert clusters. Physical
    // AABBs make candidate rejection conservative for arbitrarily wide tiles.
    DeviceVector<T> large_bounds;

    // Pair list (CSR)
    DeviceVector<int> pair_counts;          // [num_clusters] per-cluster pair count
    DeviceVector<int> row_ptr;              // [num_clusters + 1]
    DeviceVector<int> owner;                // CSR row of each entry during mask construction
    DeviceVector<std::uint8_t> pair_images; // Rebuild only, never reused for forces.
    DeviceVector<int> col_idx;              // [num_pairs]
    /// [num_pairs * kMaskWords] Multi-word interaction masks.
    DeviceVector<uint64_t> interaction_mask;
    DeviceVector<char> prefix_temp;

    // Slot-ordered reference positions for the Verlet-skin rebuild check
    // (the cluster positions of the last full rebuild; consumed by the skin
    // gate each step) and the per-cluster single-copy images of the step.
    DeviceVector<pos_t> ref_x, ref_y, ref_z;
    DeviceVector<ClusterImage> images;
    DeviceVector<force_t> buffer;   ///< Each slot's part of the skin, fixed at the rebuild.
    DeviceVector<ClusterSite> site; ///< Live positions and rows, one word per slot.

    // The Hilbert/cluster/AABB/CSR pipeline is the CUDA MD force source of
    // truth. Allocate at build-time capacity; invalidate_inputs can reuse
    // these buffers for a smaller owned+ghost atom set.
    void resize_cluster_csr(int n, int n_clusters)
    {
        spatial_keys.resize(n);
        atom_indices.resize(n);
        spatial_sorted.resize(n);
        indices_sorted.resize(n);

        int padded = n_clusters * kClusterSize;
        cluster_x.resize(padded);
        cluster_y.resize(padded);
        cluster_z.resize(padded);
        ref_x.resize(padded);
        ref_y.resize(padded);
        ref_z.resize(padded);
        images.resize(n_clusters);
        buffer.resize(padded);
        site.resize(padded);
        original_index.resize(padded);
        atom_slot.resize(n);
        cluster_count.resize(n_clusters);

        aabb_min_x.resize(n_clusters);
        aabb_min_y.resize(n_clusters);
        aabb_min_z.resize(n_clusters);
        aabb_max_x.resize(n_clusters);
        aabb_max_y.resize(n_clusters);
        aabb_max_z.resize(n_clusters);
        large_bounds.resize(6 * ((n_clusters + kClusterSize - 1) / kClusterSize));

        pair_counts.resize(n_clusters);
        row_ptr.resize(n_clusters + 1);
    }

    void resize_pairs(int num_pairs)
    {
        col_idx.resize(num_pairs);
        owner.resize(num_pairs);
        // A later cell or atom count can enable shared imaging without
        // rebuilding these buffers. Reserve one byte per possible entry.
        pair_images.resize(num_pairs);
        interaction_mask.resize(static_cast<std::size_t>(num_pairs) * kMaskWords);
    }
};

/// Atoms whose masses lie in the same half octave share a buffer. Class 0
/// takes the massless sites. The others repeat after 15.5 octaves, so no unit
/// of mass runs out of classes, and atoms that share one by accident only get
/// the buffer of the faster ones.
inline constexpr int kMassClasses = 32;
__device__ __forceinline__ int mass_class(mixed_t mass)
{
    const auto m = static_cast<float>(mass);
    if (!(m > 0))
        return 0;
    constexpr int turn = kMassClasses - 1;
    const int half_octave = static_cast<int>(floorf(2 * log2f(m))) % turn;
    return 1 + (half_octave < 0 ? half_octave + turn : half_octave);
}

/// @brief The part of the skin that each mass class gets, and the motion that
///        decides it.
struct MotionBuffers
{
    /// Largest use of a buffer in the life of a list: the displacement plus
    /// the share of the cell motion. Zero between rebuilds, like `atoms`.
    float moved[kMassClasses];
    int atoms[kMassClasses];
    /// Mean of `moved` over lists, in units of its mean over the atoms.
    float share[kMassClasses];
    int lists; ///< Lists that `share` has seen, up to its memory.
    force_t size[kMassClasses];
    force_t largest;
};

/// @brief Device control words of one neighbor list, written only by kernels.
///
/// The skin gate accumulates `motion`, consumes `force` (set by the host
/// stream before a forced rebuild), and publishes `rebuilt` for consumers
/// that keep rebuild-time state. `overflow` is the CSR capacity verdict of
/// the current rebuild; `done` is the last-block counter; `rebuilds` counts
/// rebuilds for introspection after the run.
struct Control
{
    std::uint8_t* mask_images = nullptr; // Current rebuild only. Null selects per-pair imaging.
    int motion = 0;
    int force = 0;
    int rebuilt = 0;
    int overflow = 0;
    unsigned done = 0;
    int rebuilds = 0;
    int ago = 0;                       ///< Gates since the last rebuild.
    unsigned long long generation = 0; ///< Unique id of the published masks.

    // A kept order makes the clusters wider. The gate adds up what the pair
    // kernels lost to that, and lets the next rebuild sort when the loss has
    // reached the time of a sort.
    int forced = 0;          ///< The current rebuild was asked for by the host.
    int sort = 0;            ///< The current rebuild sorts the atoms.
    int sorted = 0;          ///< The last rebuild did: its time is the new reference.
    int sorted_rows = -1;    ///< Live rows of the kept order.
    float step_time = 0;     ///< `PairList::step_time`.
    float shortest_time = 0; ///< Least `step_time` since the last sort [ms].
    float lost_time = 0;     ///< Sum of the excess over it, one term per gate [ms].
    MotionBuffers motion_buffers{};
    BoxGeometry<force_t> box; ///< `PairList::box`.
};

void launch_update_inverse_cell(const geom_t* box, force_t* inverse, cudaStream_t stream = nullptr);

template <typename T>
/// Rows at or past `*live_atoms` (when non-null: a device count of the
/// live rows, `<= num_atoms`) get the largest key, so the stable sort puts
/// them after every live row and they become pad slots.
void launch_compute_spatial_keys(const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z, int num_atoms,
                                 const int* live_atoms, const force_t* inv_cell, bool periodic, uint32_t* spatial_keys,
                                 int* atom_indices, cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

/// `live_atoms` (nullable) is the device count of the live rows.
bool launch_bake_csr_exclusions(const int* row_ptr, const int* col_idx, const int* original_index, const int* atom_slot,
                                int num_atoms, const int* live_atoms, int num_clusters, const int* excl_offsets,
                                const int* excl_partners, double special_scale, uint64_t* masks,
                                cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

/// With `nearest`, each cluster enters its group by the periodic copy next to
/// the first one. For readers that take every image of a group.
void launch_large_cluster_bounds(ClusterBounds bounds, int num_clusters, force_t* large_bounds,
                                 cudaStream_t stream = nullptr, const Box* nearest = nullptr ATV_REBUILD_GATE_DEFAULT);

/// Fills each CSR row. When `overflow` is set the CSR is emptied instead
/// (every row offset zero), so no consumer reads past the reserve.
template <typename T>
void launch_fill_cluster_pairs(ClusterBounds bounds, const force_t* large_bounds, int num_clusters, bool periodic,
                               T cutoff_plus_skin_sq, ATV::cuda::Box box, int* row_ptr, int* col_idx, int* owner,
                               const Control* image_control, const int* overflow,
                               cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

template <typename T>
void launch_count_cluster_pairs(ClusterBounds bounds, const force_t* large_bounds, int num_clusters, bool periodic,
                                T cutoff_plus_skin_sq, ATV::cuda::Box box, int* pair_counts,
                                cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

/// Writes the CSR sentinel row_ptr[num_clusters] and the capacity verdict:
/// `*overflow = total > capacity`, raising `ForceFault::kCapacity` with the
/// needed entry count. `fault` may be null (build-time measurement).
void launch_close_csr(int* row_ptr, const int* pair_counts, int num_clusters, int capacity, int* overflow,
                      ForceFault* fault, cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

/// Width of a Hilbert key, and of the digit that one pass of CUB's radix
/// sort takes from it.
inline constexpr int kSpatialKeyBits = 30;
inline constexpr int kRadixDigitBits = 8;

/// Stable sort by the leading `key_bits` bits of the keys.
void launch_radix_sort(uint32_t* keys_in, uint32_t* keys_out, int* values_in, int* values_out, int num_items,
                       int key_bits, DeviceVector<char>& temp, cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

void launch_exclusive_sum(const int* input, int* output, int num_items, DeviceVector<char>& temp,
                          cudaStream_t stream = nullptr);

// Query the maximum temp-storage bytes that CUB radix sort and exclusive
// sum will require for `n_atoms` items / `n_clusters` items, so the
// caller can pre-size DeviceVector<char> temps in build() and avoid any
// cudaMalloc in the per-step launch() path.
//
// Returns {sort_bytes, scan_bytes_atoms, scan_bytes_clusters}. The
// extra `scan_bytes_clusters` covers `prefix_temp` used over
// `pair_counts[num_clusters]` in `launch_exclusive_sum`.
struct CubTempBytes
{
    std::size_t sort_bytes;
    std::size_t scan_bytes_atoms;
    std::size_t scan_bytes_clusters;
};
CubTempBytes query_cub_temp_bytes(int num_atoms, int num_clusters);

/// @brief What a tile search needs from the scatter beyond the positions.
struct SearchLayout
{
    const mixed_t* mass = nullptr;  ///< Per row, or null: one class for all.
    const force_t* sizes = nullptr; ///< Buffer of each mass class.
    force_t* buffer = nullptr;      ///< Out: buffer of each slot, or null.
    bool nearest = false;           ///< A box takes every atom next to the first of its cluster.
    Box box{};
};

// Fused scatter-to-cluster + AABB computation. Sorted positions at or past
// `*live_atoms` (nullable device count) are pad slots; a cluster of pads
// only has an empty (inverted) box and joins no cluster pair.
template <typename T>
void launch_scatter_and_aabb(
    const int* sorted_indices, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z, int num_atoms,
    const int* live_atoms, int num_clusters, pos_t* cluster_x, pos_t* cluster_y, pos_t* cluster_z, int* original_index,
    int* atom_slot, int* cluster_count, force_t* aabb_min_x, force_t* aabb_min_y, force_t* aabb_min_z,
    force_t* aabb_max_x, force_t* aabb_max_y, force_t* aabb_max_z, cudaStream_t stream = nullptr,
    const SearchLayout& search = {} ATV_REBUILD_GATE_DEFAULT);

/// When a gate may rebuild the list. The default checks on every launch.
struct RebuildCadence
{
    int every = 1;     ///< Eligible gates since the last rebuild: multiples.
    int delay = 0;     ///< Gates without a rebuild after a rebuild.
    bool check = true; ///< Rebuild only after motion past the trigger.
    bool operator==(const RebuildCadence&) const = default;
};

/// Slot-ordered live state of the cluster list: what the skin gate reads
/// (the slot map, the slot-ordered reference positions of the last rebuild)
/// and publishes (live slot positions, per-cluster images).
struct ClusterSlots
{
    const int* enabled = nullptr;
    RebuildCadence cadence;
    const int* orig_index = nullptr;
    int num_slots = 0; ///< num_clusters * kClusterSize.
    const pos_t* ref_x = nullptr;
    const pos_t* ref_y = nullptr;
    const pos_t* ref_z = nullptr;
    pos_t* cl_x = nullptr;
    pos_t* cl_y = nullptr;
    pos_t* cl_z = nullptr;
    ClusterImage* images = nullptr;
    double image_cut = 0.0; ///< Pair cutoff the images must cover [Å].
    ClusterSite* site = nullptr;
    BoxGeometry<force_t>* box = nullptr; ///< Out: the cell of these positions.
    const force_t* buffer = nullptr;     ///< Each slot's part of the skin; null: half of it.
    float sort_time = 0;                 ///< Time of one sort [ms]; 0: every rebuild sorts.
    int num_rows = 0;
    const int* live_atoms = nullptr; ///< Device count of the live rows, or null for all.
};

/// The conditional node that a kernel decides. HIP has none.
#ifdef ATV_GPU_HIP
struct SkinGateHandle
{
};
#else
using SkinGateHandle = cudaGraphConditionalHandle;
#endif

/// Current-step skin gate, one thread per cluster slot. Each slot's atom is
/// read once: stored as the live cluster position, folded into its
/// cluster's single-copy image, and tested against the slot's reference
/// position. Every block reduces "an atom moved more than its part of the skin
/// less half the reference-cell corner motion, or the cell motion alone
/// consumed the skin"; the last block applies the cadence and the forced flag,
/// decides whether the rebuild sorts,
/// publishes `control->rebuilt`, advances the rebuild count and mask
/// generation, and sets the conditional rebuild handle. Must run inside the
/// graph that owns `handle`.
#ifdef ATV_GPU_HIP
void launch_hip_skin_gate(const ClusterSlots& slots, const pos_t* x, const pos_t* y, const pos_t* z, double skin,
                          Box box, const Box* reference_box, Control* control, cudaStream_t stream);
#endif

#ifndef ATV_GPU_HIP
template <typename T>
void launch_skin_gate(const ClusterSlots& slots, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z,
                      double skin, Box box, const Box* reference_box, Control* control,
                      cudaGraphConditionalHandle handle, cudaStream_t stream = nullptr);
#endif
/// The gate's publication without the gate: live slot positions and
/// cluster images (after a rebuild's scatter, and every step of a
/// driver-cadence list).
template <typename T>
void launch_refresh_clusters(const ClusterSlots& slots, const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z,
                             Box box, cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);
/// Advances the mask generation without a skin gate (multi-GPU rebuild).
void launch_publish_generation(Control* control, cudaStream_t stream = nullptr);

/// Copy the rebuilt cluster positions into the slot-ordered skin reference.
void launch_snapshot_ref_slots(const pos_t* pos_x, const pos_t* pos_y, const pos_t* pos_z, pos_t* ref_x, pos_t* ref_y,
                               pos_t* ref_z, int num_atoms, cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

/// Interaction masks at the search radius for every CSR entry. The entry
/// count is read on the device (`row_ptr[num_clusters]`); the grid is sized
/// for `tiles` entries and strides over the live entries. A null image
/// control or scratch pointer requests ordinary per-pair imaging.
template <typename T>
void launch_compute_csr_masks(const pos_t* cluster_x, const pos_t* cluster_y, const pos_t* cluster_z,
                              const int* row_ptr, const int* col_idx, const int* owner, const int* original_index,
                              const Control* image_control, int num_clusters, int tiles, T search_sq,
                              ATV::cuda::Box box, uint64_t* masks,
                              cudaStream_t stream = nullptr ATV_REBUILD_GATE_DEFAULT);

} // namespace ATV::cuda::md::nlist
