/// @file cuda/neighbor/neighbor_list.cuh
/// @brief NeighborList -- cluster-based pair-building component with full lifecycle.
///
/// Demonstrates the build/launch/destroy lifecycle:
/// - build(): allocates owned PairList and all internal GPU buffers.
/// - launch(): one graph launch: a device skin gate and a conditional
///   hierarchical tile rebuild. No allocation and no host readback; the
///   rebuild decision and capacity verdict stay on the device.
/// - destroy(): frees PairList and all internal buffers.
///
/// Cross-driver component: returns empty default_bindings(), must be
/// bound explicitly via `sim.on(phase).add(NeighborList{...})`.
/// CUDA-free header.
#pragma once
#include "atomiverse/core/role.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV::cuda
{

namespace md::nlist
{
struct TileSource;
}

/// @brief Cluster tile width (atoms per cluster). Must match
///        `md::nlist::kClusterSize` in the neighbor implementation.
inline constexpr int kNeighborClusterSize = 32;

/// @brief uint64 words of interaction mask per CSR cluster-pair (32×32 bits).
inline constexpr int kClusterMaskWords = 16;

/// @brief Read the 32-bit j-interaction flags for i_slot of CSR pair p.
__host__ __device__ inline std::uint32_t cluster_mask_jbits(const std::uint64_t* mask, int pair_idx, int i_slot)
{
    const auto* rows =
        reinterpret_cast<const std::uint32_t*>(mask + static_cast<std::size_t>(pair_idx) * kClusterMaskWords);
    return rows[i_slot];
}

/// @brief Single periodic copy of one cluster for the step, from its live
///        coordinates.
///
/// `single` = 1 when every atom within the list cutoff of any cluster atom
/// lies strictly inside the half cell centred at `center`: wrapping both the
/// cluster and its partners to the image nearest `center` then replaces the
/// per-pair minimum image. Orthorhombic cells only; zero otherwise.
struct ClusterImage
{
    force_t center[3];
    int single;
};

/// @brief One cluster slot as a force kernel reads it: the live position and
///        the atom row, negative for a pad slot. In FP32 one 16-byte load.
struct alignas(4 * sizeof(pos_t)) ClusterSite
{
    pos_t x, y, z;
    int row;
};

/// @brief Work of the pair consumers that runs with every list rebuild.
///
/// Each hook enqueues on the given stream (a `cudaStream_t`) inside the
/// rebuild, after the list is final, so a consumer that keeps derived
/// per-rebuild state (packed tiles) runs exactly when the list changes,
/// without a separate device decision or launch. A hook reads the new list,
/// positions and cell, and writes only storage of its owner: forces that do
/// not read the list run at the same time. Owners remove their hook before
/// they are destroyed.
///
/// The cluster-pair CSR and its masks take most of the time of a rebuild. A
/// list whose every consumer searches the sorted clusters itself leaves them
/// out. All others keep them: a consumer that reads them calls
/// `require_cluster_pairs()` in its `build()`, or attaches a hook, which
/// counts as a reader unless it says otherwise.
struct RebuildHooks
{
    /// What a hook reads of the list.
    enum class Reads
    {
        cluster_pairs, ///< The CSR and the masks.
        clusters,      ///< Only the sorted clusters (`PairList::source`).
    };
#ifdef ATV_GPU_HIP
    using Enqueue = std::function<void(void*, const int*)>;
#else
    using Enqueue = std::function<void(void*)>;
#endif
    struct Hook
    {
        const void* owner;
        Enqueue enqueue;
        Reads reads;
    };
    std::vector<Hook> list;
    std::uint64_t version = 0; ///< Bumped on every change (recapture).
    bool required = false;     ///< A consumer without a hook reads the CSR.
    void add(const void* owner, Enqueue enqueue, Reads reads = Reads::cluster_pairs)
    {
        list.push_back({owner, std::move(enqueue), reads});
        ++version;
    }
    /// @brief Keep the cluster-pair CSR and its masks until the list is destroyed.
    void require_cluster_pairs()
    {
        required = true;
        ++version;
    }
    /// @return Whether a rebuild must write the CSR and the masks. True
    ///         without any consumer, who could not be asked.
    [[nodiscard]] bool cluster_pairs() const
    {
        return required || list.empty() ||
               std::ranges::any_of(list, [](const Hook& h) { return h.reads == Reads::cluster_pairs; });
    }
    void remove(const void* owner)
    {
        std::erase_if(list, [&](const Hook& h) { return h.owner == owner; });
        ++version;
    }
};

/// @brief Neighbor pair list -- all arrays on device.
///
/// Not part of `cuda::Frame`. Owned by `NeighborList` -- allocated in
/// `build()`, populated in `launch()`, freed in `destroy()` -- and published
/// to consumers as a non-owning `const PairList*` on `cuda::Context`,
/// mirroring `cpu::NeighborList` / `cpu::Context::pair_list`.
/// The cluster coordinate copies keep the stored coordinate type `pos_t`.
struct PairList
{
    double cutoff = 0; ///< Physical interaction radius in run length units.
    double skin = 0;   ///< Resolved additional search radius in run length units.
    // ── Cluster neighbor CSR ────── FULL neighbor: every neighboring
    // cluster in both directions. Addresses are stable across the run;
    // rebuilt in place on each skin-gated rebuild. orig_index maps (cluster *
    // kClusterSize + slot) → atom index; pad slots hold a negative sentinel.
    // cl_row_ptr, cl_col_idx and cl_mask are null before the first launch and
    // in a run where no consumer reads them
    // (`RebuildHooks::require_cluster_pairs`).
    const int* cl_row_ptr = nullptr;    ///< [num_clusters+1] CSR row offsets.
    const int* cl_col_idx = nullptr;    ///< neighbor cluster indices (full).
    const int* cl_orig_index = nullptr; ///< cluster slot -> global atom index.
    /// Per-CSR-entry multi-word interaction mask: `kClusterMaskWords` uint64s
    /// per entry (32×32 bitflags). See `cluster_mask_jbits`.
    const uint64_t* cl_mask = nullptr;
    /// Live cluster-slot positions (Å, the primary coordinate), length
    /// `num_clusters * kNeighborClusterSize`. Every `launch()` refreshes them:
    /// the skin gate reads each slot's atom once and stores it here (and a
    /// rebuild re-sorts them), so force kernels read their tiles coalesced
    /// without a gather of their own. Pad slots hold 1e30.
    const pos_t* cl_x = nullptr;
    const pos_t* cl_y = nullptr;
    const pos_t* cl_z = nullptr;
    /// Per-cluster single-copy image of the step (`ClusterImage`), refreshed
    /// with `cl_x`; meaningful in orthorhombic cells.
    const ClusterImage* cl_image = nullptr;
    /// The same slots as single words (`ClusterSite`), refreshed with `cl_x`.
    const ClusterSite* cl_site = nullptr;
    /// The cell of `cl_x` in force precision, refreshed with it.
    const BoxGeometry<force_t>* box = nullptr;
    int num_clusters = 0;          ///< cluster count (host scalar).
    int cluster_pair_capacity = 0; ///< Build-time directed CSR reserve.
    /// The sorted clusters of the last rebuild for a consumer that searches
    /// them itself; valid inside its hook and until the next rebuild.
    const md::nlist::TileSource* source = nullptr;
    /// Device word: nonzero when the current step rebuilt the list. The live
    /// directed entry count is `cl_row_ptr[num_clusters]` on the device.
    const int* rebuilt = nullptr;
    /// Device word: unique id of the published list; zero before the first
    /// rebuild. Survives provider replacement and address reuse.
    const unsigned long long* generation = nullptr;
    /// Device word: the time of one step's pair kernels for the current list
    /// [ms]. Zero at the start of a rebuild; a consumer that has measured its
    /// kernels adds its part in its hook. The list keeps the order of its
    /// atoms until the growth of this time has cost as much as a new sort;
    /// while it is zero, every rebuild sorts.
    float* step_time = nullptr;
    /// Rebuild-time consumer work, run inside every rebuild (owned by the
    /// NeighborList).
    RebuildHooks* hooks = nullptr;
};

/// @brief Cluster-based neighbor list builder.
///
/// Sorts the atoms along a Hilbert curve into clusters and bounds them. Tile
/// consumers search these clusters in their rebuild hook. For all others it
/// also writes the exact directed cluster CSR (hierarchical AABB rejection)
/// with geometric interaction masks.
///
/// In an MD run without such a CSR, each atom has its own part of the skin.
/// A pair is listed up to cutoff + b_i + b_j, and the list serves until an
/// atom has moved by its b. Light atoms move farther, so the b of a mass class
/// is proportional to the motion measured for it, at the same number of
/// listed pairs as with b = skin / 2 for all.
///
/// @see PairList for the output data structure
class NeighborList : public Component, public NeighborProvider
{
  public:
    /// @brief Neighbor-list builds report under Neigh.
    /// @return `ProfileCategory::neigh`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::neigh; }
    /// @brief Construct with cutoff and optional skin width.
    /// @param cutoff Interaction cutoff [Angstrom].
    /// @param skin Verlet skin width [length]; unset, the default of the run's
    ///        unit style (`units::UnitSystem::skin`), resolved at build.
    /// @param every An MD run may rebuild on every N-th step after the last
    ///        rebuild (default 1). Other loops check on every launch.
    /// @param delay An MD run does not rebuild for this many steps after a
    ///        rebuild (default 0).
    /// @param check Rebuild only when an atom moved more than its part of the
    ///        skin (default). `false` rebuilds on every `every`/`delay`-eligible
    ///        step.
    /// @throws std::invalid_argument for a nonpositive cutoff or `every`, a
    ///         negative skin or `delay`, or a value that is not finite.
    explicit NeighborList(double cutoff, std::optional<double> skin = std::nullopt, int every = 1, int delay = 0,
                          bool check = true);

    ~NeighborList() override;
    NeighborList(const NeighborList&) = delete;
    NeighborList& operator=(const NeighborList&) = delete;
    NeighborList(NeighborList&&) noexcept;
    NeighborList& operator=(NeighborList&&) noexcept;

    /// @brief Reserve the directed cluster-pair entries before the run.
    /// @param entries Reserved entries. Zero (default) measures the initial
    ///        list and adds density-based headroom. A rebuild that outgrows
    ///        the reserve raises `ForceFault::kCapacity`.
    /// @throws std::invalid_argument for a negative count.
    void set_cluster_pair_capacity(int entries);

    /// @brief Component name.
    /// @return "neighbor_list".
    [[nodiscard]] std::string name() const override { return "neighbor_list"; }
    [[nodiscard]] Role role() const override { return role_bit(RoleFlag::FrameImmutable); }

    /// @brief Identifies this component as the neighbor-list supplier
    ///        for the typed query of `cuda::Driver`.
    [[nodiscard]] const NeighborProvider* as_neighbor_provider() const override { return this; }

    /// @brief Allocate the owned PairList + all internal GPU buffers, and
    ///        publish the pair list to `ctx.runtime.md.pair_list`.
    ///
    /// Cluster capacity uses the larger of twice the exact initial count
    /// and max(128, 8*rho*sphere(search)/32) entries per cluster, bounded by
    /// the full nc*nc list. `set_cluster_pair_capacity` overrides this
    /// measurement.
    ///
    /// @param ctx Build context with Runtime and DeviceFrame.
    void build(const BuildContext& ctx) override;

    /// @brief Rebuild pair list from current positions, gated by the
    ///        Verlet-skin rebuild check — decided on the device.
    ///
    /// One graph launch per step: the skin gate checks current minimum-image
    /// motion against each atom's part of the skin (and any cell change) and
    /// selects a conditional rebuild body: Hilbert sort (if the old order has
    /// become too costly, see `PairList::step_time`), scatter+AABB,
    /// 32-cluster group bounds and a snapshot of the reference positions,
    /// then the consumer hooks. If a
    /// consumer reads the cluster pairs (`RebuildHooks::cluster_pairs`), also
    /// exact count, prefix scan, capacity verdict, CSR fill, geometric masks
    /// and optional exclusion baking, before the hooks. The
    /// first launch forces a rebuild; in an MD run the device step count since
    /// the last rebuild applies `every` and `delay`. An outgrown reserve empties the CSR and
    /// raises `ForceFault::kCapacity`, freezing the run at that step. The
    /// graph is captured on the first launch after any input change.
    ///
    /// Re-publishes the owned pair list to `ctx.runtime.md.pair_list`.
    ///
    /// @param ctx Launch context with Runtime and DeviceFrame.
    void launch(const LaunchContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }

    /// @brief A geometry or cell change between runs: take the frame's atom
    ///        count (<= the build-time capacity; the buffers are reused, no
    ///        reallocation) and force a full rebuild on the next launch().
    ///
    /// (A frame whose live row count the device decides,
    /// `Frame::row_counts`, keeps the build-time count here and bounds every
    /// rebuild by that device word instead.)
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;

    /// @brief Rebuild the list ONLY on explicit request (first launch after a
    ///        an input change), never via the per-step Verlet-skin auto-gate.
    ///
    /// The multi-GPU driver reneighbors on a fixed cadence (every N steps) and
    /// owns the rebuild trigger, so the skin auto-gate is redundant — and it
    /// false-fires on ghost rows (refreshed cross-GPU each step, ref mismatch),
    /// causing many spurious rebuilds. Single-GPU leaves this false and keeps
    /// the displacement-driven gate.
    void set_rebuild_on_request(bool on) { rebuild_on_request_ = on; }

    /// @brief Enqueue a full cluster rebuild for driver-owned cadence
    ///        (multi-GPU). Nothing is read back: rows past
    ///        `Frame::row_counts[1]` (when set) are pad slots, and an
    ///        outgrown CSR reserve raises `ForceFault::kCapacity` on the
    ///        device. Subsequent launch() calls republish without rebuilding.
    void rebuild_issue(const LaunchContext& ctx);

    /// @brief Free the owned PairList + all internal buffers.
    /// @param ctx Destroy context with Runtime and DeviceFrame.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Access the owned neighbor pair list.
    /// @return Device-resident pair list (valid after `build()`).
    [[nodiscard]] const PairList& pairs() const { return pairs_; }

    /// @brief Get interaction cutoff.
    /// @return Interaction cutoff [Angstrom].
    [[nodiscard]] double cutoff() const { return cutoff_; }

    /// @brief Get Verlet skin width.
    /// @return Skin width [Angstrom].
    [[nodiscard]] double skin() const { return skin_; }

    /// @brief Number of full neighbor-list rebuilds since `build()`.
    ///
    /// For tests: a quiescent system rebuilds at most O(1) times over many steps. Not a public
    /// contract.
    /// Reads the device counter; call outside a run (it synchronizes).
    /// @return Rebuild count over the lifetime of this component.
    [[nodiscard]] int rebuild_count() const;

    /// @brief Candidate cluster pairs (directed CSR entries) of the latest
    ///        rebuild, before exact masks (diagnostics). Reads the device
    ///        CSR; call outside a run (it synchronizes).
    /// @return Entry count [dimensionless]; 0 when no consumer reads the
    ///         cluster pairs.
    [[nodiscard]] int candidate_tiles() const;

    /// Captured into the step graph after the forced first rebuild.
    [[nodiscard]] bool graph_capturable() const override;
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    [[nodiscard]] ForceAccess force_access() const override
    {
        return typeid(*this) == typeid(NeighborList) ? ForceAccess::neighbor_list : ForceAccess::barrier;
    }
    [[nodiscard]] KineticAccess kinetic_access() const override { return KineticAccess::none; }

  private:
    void publish_cluster_pairs_();
    [[nodiscard]] bool sizes_buffers_(const Context& ctx) const;

    double cutoff_;                   ///< Interaction cutoff [Angstrom].
    double skin_;                     ///< Verlet skin width [length].
    bool skin_explicit_;              ///< Constructed with a skin.
    int every_, delay_;               ///< MD rebuild cadence [steps].
    bool check_;                      ///< Displacement-gated rebuild.
    int cluster_pair_capacity_ = 0;   ///< Explicit CSR capacity; zero = estimate.
    bool rebuild_on_request_ = false; ///< Skip the skin auto-gate (multi-GPU).
    PairList pairs_;                  ///< Owned device pair list (allocated in build()).
    RebuildHooks hooks_;              ///< Consumer rebuild work (see `PairList::hooks`).
    struct State;                     ///< Opaque GPU state (pimpl, defined in .cu).
    std::unique_ptr<State> state_;    ///< Internal GPU buffers.
};

} // namespace ATV::cuda
