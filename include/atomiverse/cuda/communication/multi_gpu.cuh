#pragma once

/// @file cuda/communication/multi_gpu.cuh
/// @brief MultiGpu — single-process multi-GPU MD orchestrator. Owns the
///        DeviceManager and a 3D SpatialGrid, splits a global cpu::Frame into
///        one device-resident subdomain frame per GPU, and drives the
///        Verlet-cadence step loop: partition / gather, the 3-axis cascade
///        halo (build_halo) + per-step position forward_comm and force
///        reverse_comm, atom migration across subdomains, the per-subdomain
///        cluster neighbor-list force path, and velocity-Verlet NVE — all
///        without MPI (ghost/migration traffic is cudaMemcpyPeerAsync).
///
/// **Device-decided counts.** A subdomain's owned and ghost counts live on
/// its device (`cuda::Frame::row_counts`); migration and the halo change them
/// without telling the host, and every row-ranged kernel stops at them. On
/// more than one GPU the frame's host counts are reserves: `n_local_ ==
/// n_atoms_ == capacity`, `n_ghost_ == 0`. Every transfer moves a fixed,
/// setup-sized reserve of rows (a header word carries the live count), so the
/// host issues the same work whatever the device decided. A reserve that a
/// transfer outgrows raises `ForceFault::kDomainReserve` and freezes the run.
/// The step loops therefore never synchronize the host with a device (iron
/// law 10): cross-device order is carried by events on the copies. Only
/// setup (`partition`, `setup_force_engine`, `setup_bonded`,
/// `enable_special_bonds`, the first `build_halo` of a wider cutoff) and the
/// end-of-run retrieve synchronize. The accessors (`n_local`, `n_ghost`,
/// `gather*`, `bonded_energy` after `compute_*`) read the device and so wait
/// for it; they are for use outside the run loops.
///
/// gather()/gather_forces() merge owned atoms back into a global cpu::Frame by
/// persistent tag (so they survive migration). Energy/virial are summed on the
/// host after a run (no device-side cross-GPU reduction).

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "atomiverse/core/profile.h"
#include "atomiverse/core/unit_system.h"

#include "atomiverse/cuda/communication/spatial_grid.cuh"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/device_manager.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
// Force families are composed by abstract base pointer + factory; concrete
// styles are pulled in only by the default factories in multi_gpu_bonded.cu
// and multi_gpu_run.cu.
#include "atomiverse/cuda/longrange/kspace.cuh"
#include "atomiverse/cuda/potentials/angle.cuh"
#include "atomiverse/cuda/potentials/bond.cuh"
#include "atomiverse/cuda/potentials/dihedral.cuh"
#include "atomiverse/cuda/potentials/pair.cuh"

namespace ATV
{
namespace cpu
{
class Frame;
}
namespace cuda
{
class EventRing;
namespace md
{

namespace nlist
{
struct AtomCellSortBuffers; // reused per-slot cell-sort scratch (impl detail)
}

class MultiGpu
{
  public:
    /// @param n_gpus  Subdomains / GPUs to use (<=0 ⇒ all visible).
    explicit MultiGpu(int n_gpus = -1);
    ~MultiGpu();
    MultiGpu(const MultiGpu&) = delete;
    MultiGpu& operator=(const MultiGpu&) = delete;

    /// @brief Unit style of this engine (default lj). Every factor its
    ///        integrators and force fields use (ftm2v, qqrd2e, boltz, ...) is
    ///        read from it; set it before `partition`.
    /// @throws std::invalid_argument on an unknown style.
    void set_units(std::string_view style)
    {
        units_ = units::from_style(style);
        for (auto& c : ctx_)
            c.units = units_;
    }
    /// @brief The engine's unit style.
    [[nodiscard]] const units::UnitSystem& units() const noexcept { return units_; }

    [[nodiscard]] int count() const { return dm_.count(); }
    [[nodiscard]] const DeviceManager& devices() const { return dm_; }
    [[nodiscard]] const SpatialGrid& domain() const { return *grid_; }

    /// @brief Split `global` by owner slab and materialize each subdomain on
    ///        its GPU. Frees any prior frames. Setup: synchronizes.
    /// @param global Whole system.
    /// @param ghost_headroom Rows each subdomain reserves past its owned
    ///        atoms, as a fraction of them (at least 64): the room for halo
    ///        ghosts and arriving migrants. It also sizes each halo transfer:
    ///        `(1 + ghost_headroom) x` the rows it carried when first built.
    /// @param migrate_headroom Rows one subdomain may send another in one
    ///        migration, as a fraction of the largest owned count (at least
    ///        64).
    /// @throws std::invalid_argument for an atom without a positive mass: the
    ///         subdomains integrate their atoms.
    void partition(const cpu::Frame& global, double ghost_headroom = 0.5, double migrate_headroom = 0.1);

    /// Owned atom count on subdomain `slot` (reads the device: waits for it).
    [[nodiscard]] int n_local(int slot) const;
    /// Ghost atom count on subdomain `slot` (reads the device: waits for it).
    [[nodiscard]] int n_ghost(int slot) const;
    /// The device frame for `slot` (owned in [0,n_local), ghosts in [n_local,
    /// n_local+n_ghost)). On more than one GPU its host counts are reserves;
    /// the live counts are `row_counts` on the device.
    [[nodiscard]] const cuda::Frame& frame(int slot) const { return frames_[slot]; }
    /// Wait until every device has finished the work enqueued so far.
    void synchronize() const;

    /// Establish the ghost set (a reneighbor-cadence operation). For each
    /// face, each subdomain selects its owned atoms within `cutoff` of that
    /// face boundary and sends them to the face-neighbor GPU, appended as
    /// ghosts in [n_local, n_local+n_ghost). Positions are raw global
    /// coordinates (the neighbor list min-images against the global box).
    /// Ghost x/y/z/tag/type travel in one packed transfer per face. The
    /// selection is recorded (the halo plan) so `forward_comm` refreshes ghost
    /// positions and `reverse_comm` returns ghost forces without reselecting.
    /// Communication is a 3-axis CASCADE (x, then y, then z): the y-pass
    /// forwards owned+x-ghost atoms and the z-pass owned+x+y-ghosts, so
    /// edge/corner ghosts reach diagonal-neighbor GPUs. Within an axis the
    /// sendable set is snapshotted at the axis start. Asynchronous, except
    /// the first call with a cutoff wider than any before it: that one sizes
    /// the transfer reserves from the rows it moved (setup, synchronizes).
    void build_halo(double cutoff);

    /// Refresh ghost POSITIONS through the plan of the last `build_halo`.
    /// The ghost SET is unchanged; valid while no atom moved more than the
    /// neighbor-list skin since `build_halo`. Asynchronous: ordered after the
    /// work already enqueued on every device (stream and events), no host
    /// synchronization.
    void forward_comm();

    /// Reverse halo (force communicate), the adjoint of `forward_comm`:
    /// replays the plan in reverse cascade order (z, y, x), shipping each
    /// ghost row's force to the row it was copied from and adding it there
    /// (fixed point: exact and order-independent). After it, any force a
    /// kernel deposited on a ghost row (a bonded partner owned elsewhere) is
    /// on its owner. Call once per step after all force kernels.
    /// Asynchronous like `forward_comm`.
    void reverse_comm();

    /// Rebuild the per-subdomain flat bonded tuple lists (BondList/AngleList/
    /// DihedralList) from the per-atom topology (global tags), resolving each
    /// partner tag to a local (owned or ghost) row through a device tag map
    /// over the current owned+ghost rows; with special bonds enabled also the
    /// pair exclusion lists. Reneighbor cadence (after `build_halo`); no-op
    /// without bonded topology. A partner missing from the rows raises
    /// `ForceFault::kHalo`. Asynchronous; the tuple counts are on the device
    /// (`bonds.n_bonds`, ...).
    void rebuild_bonded_tuples();

    // ── Force-family factories ────────────────────────────────────────────
    // One instance built PER subdomain; an empty factory selects the built-in
    // default (LJ pair / harmonic bonded).
    using PairFactory = std::function<std::unique_ptr<cuda::Pair>()>;
    using KSpaceFactory = std::function<std::unique_ptr<cuda::KSpace>()>;
    using BondFactory = std::function<std::unique_ptr<cuda::Bond>()>;
    using AngleFactory = std::function<std::unique_ptr<cuda::Angle>()>;
    using DihedralFactory = std::function<std::unique_ptr<cuda::Dihedral>()>;

    /// Set up the per-subdomain cross-GPU bonded force engine. Call after
    /// `setup_force_engine`. One `cuda::BondHarmonic` per subdomain, built
    /// with the per-type spring constants `bond_K` [energy/length²] and
    /// equilibria `bond_r0` [length]. Angle (`angle_K` [energy/rad²],
    /// `angle_theta0` [rad], as `cuda::AngleHarmonic`) and dihedral
    /// (`dihedral_C`, per-type 5-coeff multi/harmonic) components are created
    /// only when their coefficient lists are non-empty. The optional factories
    /// override the concrete styles. Setup: synchronizes.
    void setup_bonded(std::vector<double> bond_K, std::vector<double> bond_r0, std::vector<double> angle_K = {},
                      std::vector<double> angle_theta0 = {}, std::vector<std::array<double, 5>> dihedral_C = {},
                      const BondFactory& bond_factory = {}, const AngleFactory& angle_factory = {},
                      const DihedralFactory& dihedral_factory = {});

    /// Compute cross-GPU bonded forces: zero each subdomain's force rows, run
    /// the bonded styles over the re-materialized tuples (depositing on owned
    /// AND ghost partner rows), then `reverse_comm()`. Each tuple is owned by
    /// one GPU, so the summed energy is the total bonded energy, read back
    /// into `bonded_energy()` (waits for the devices; an oracle for tests).
    /// Requires a prior `rebuild_bonded_tuples`.
    void compute_bonded_forces();

    /// Total potential energy of the last `compute_bonded_forces` or
    /// `compute_forces(true)` (summed across subdomains).
    [[nodiscard]] double bonded_energy() const { return bonded_energy_; }

    /// Enable special-bonds exclusion (1-2/1-3/1-4 fully excluded) on every
    /// subdomain's pair style. The exclusion lists are rebuilt on the device
    /// with the bonded tuples, from the frame's special list (required:
    /// `cpu::Frame::build_special_list`), so excluded partners resolve to
    /// local OR ghost rows, and each ghost row lists its owned partners (a
    /// cluster tile holds a pair once, in the row of the lower cluster, which
    /// may be the ghost's). Call after `setup_bonded`. Setup: synchronizes.
    void enable_special_bonds();

    /// Combined per-step force: zero the force rows, pair (owned rows, full,
    /// special-bonds excluded) + bonded (owned+ghost) + kspace, then one
    /// `reverse_comm`. Requires a prior `reneighbor`.
    /// @param read_energy  If true, wait for the devices and sum their
    ///        energies into bonded_energy() (tests, thermo). The step loops
    ///        pass false.
    void compute_forces(bool read_energy = true);

    /// Merge all subdomains' owned atoms back into one cpu::Frame (positions /
    /// velocities by tag). Waits for the devices.
    void gather(cpu::Frame& out) const;

    /// Compute LJ 12-6 forces on each subdomain's OWNED atoms from its
    /// owned+ghost set (brute force, global-box min-image). Run after
    /// `build_halo`. Halo correctness oracle for tests — production force is
    /// `compute_lj_nlist`. Asynchronous.
    void compute_lj_bruteforce(double cutoff, double epsilon, double sigma);

    /// Gather owned-atom forces back to global tag order (like gather() but
    /// for fx/fy/fz). `out` sized to the global atom count. Waits.
    void gather_forces(cpu::Frame& out) const;

    /// Run `steps` of velocity-Verlet NVE across the GPUs (brute-force LJ):
    /// each step rebuilds the halo, recomputes forces (owned, from
    /// owned+ghost), and integrates owned atoms. No migration.
    void run_nve(int steps, double dt, double cutoff, double epsilon, double sigma);

    // ── Cluster neighbor-list force path (production) ──────────────────────

    /// Construct the per-subdomain force engine (Context + NeighborList + a
    /// `cuda::Pair`). Call once after `partition`. An unset `skin`
    /// is 0.3*cutoff. Builds the halo over `cutoff + skin` (sizing its
    /// reserves) and the neighbor list and pair style over it. Setup:
    /// synchronizes.
    ///
    /// `pair_factory` builds the pair style per subdomain; when empty, the
    /// default builds `PairLJCut(epsilon, sigma, cutoff)` with stress gated
    /// off. A custom factory ignores epsilon/sigma.
    void setup_force_engine(double cutoff, double epsilon, double sigma, std::optional<double> skin = std::nullopt,
                            const PairFactory& pair_factory = {});

    /// Attach a reciprocal-space `cuda::KSpace` component per subdomain (built
    /// by `kspace_factory` and `build()`-initialized). Optional; call after
    /// `setup_force_engine`. The reciprocal sum needs a cross-GPU structure-
    /// factor reduction on >1 GPU (force-infra-04) — single-GPU only today.
    void set_kspace(const KSpaceFactory& kspace_factory);

    /// Reneighbor step: migrate atoms that crossed subdomain boundaries to
    /// their new owner GPU, rebuild the halo (cutoff+skin), re-materialize the
    /// bonded topology and rebuild the per-subdomain cluster neighbor list.
    /// Asynchronous. Call every K steps.
    void reneighbor();

    /// Re-bucket owned atoms by their CURRENT owner subdomain: each atom that
    /// left its subdomain travels with its full per-atom state to its new
    /// owner GPU (single-process equivalent of MPI_Alltoallv); the source
    /// fills the holes from its tail, the receiver appends. Ghosts are dropped
    /// (rebuilt by build_halo). Asynchronous. No-op on a single GPU.
    void migrate();

    /// Compute LJ forces on every subdomain's owned atoms via the cluster
    /// kernel (zero forces, republish the neighbor list, run the pair style).
    /// Assumes the halo/forward_comm for this step already ran. Asynchronous.
    void compute_lj_nlist();

    /// Velocity-Verlet NVE using the cluster neighbor-list force path.
    /// `reneigh_every` steps between full migrate + halo + neighbor rebuilds;
    /// positions are forward-communicated on the intervening steps.
    void run_nve_nlist(int steps, double dt, double cutoff, double epsilon, double sigma,
                       std::optional<double> skin = std::nullopt, int reneigh_every = 10);

    /// Velocity-Verlet NVE using the combined pair + bonded force path
    /// (compute_forces). Requires setup_force_engine
    /// + setup_bonded (and, for a physical PE run, enable_special_bonds)
    /// first. Every `reneigh_every` steps does a full migrate + halo +
    /// topology re-materialize + neighbor rebuild; intervening steps
    /// forward-communicate ghost positions.
    void run_nve_pe(int steps, double dt, int reneigh_every = 10);

    /// @brief Select what `run_nve_nlist` / `run_nve_pe` record into
    ///        `profile()`, and clear its samples (sites stay).
    ///
    /// At `components` and above every phase of the step loop
    /// (`multi_gpu/step/<phase>@gpu<s>`) and of `reneighbor`
    /// (`multi_gpu/reneighbor/<phase>@gpu<s>`) is bracketed on each device's
    /// stream by that device's `EventRing`. No device is synchronized for it;
    /// the samples are harvested by non-blocking queries and after the run's
    /// final synchronization. NVTX ranges `multi_gpu/<phase>/<name>` are
    /// pushed on the host whatever the level, inside `multi_gpu/run` (the
    /// step loop) followed by `multi_gpu/retrieve` (the end-of-run wait).
    /// Default `off`.
    /// @param level What to record.
    /// @throws std::length_error with more than `kMaxProfiledDevices` GPUs.
    void enable_profiling(ProfileLevel level);
    /// @brief The profile of the runs since `enable_profiling`.
    /// @return The profile (complete when a run returns).
    [[nodiscard]] const Profile& profile() const noexcept { return profile_; }
    /// Most GPUs a profiled run brackets.
    static constexpr int kMaxProfiledDevices = 64;

  private:
    /// The profiled phases of the step loops and of `reneighbor`.
    enum class Phase : std::uint8_t
    {
        vv_first,
        integrate_first,
        reneighbor,
        forward_comm,
        force,
        compute_forces,
        vv_second,
        integrate_final,
        migrate,
        cell_sort,
        build_halo,
        rebuild_bonded,
        nlist,
        kCount
    };
    /// RAII bracket of one phase on every device (defined in the .cu).
    class PhaseScope;
    friend class PhaseScope;
    /// Record each device's trace origin at the start of a run.
    void open_profiled_run_();
    /// Stamp the step and harvest every ring's completed intervals (never
    /// waits).
    void harvest_ready_(BigInt step);
    /// End of a run: wait for every device, throw a recorded force fault,
    /// close the profile (loop wall and steps).
    void retrieve_run_(double seconds, BigInt steps);
    Profile profile_{"cuda", "cuda_event"};
    std::vector<std::unique_ptr<EventRing>> rings_; ///< one per device
    /// Site of each phase on each device, registered by `enable_profiling`.
    std::vector<std::array<SiteId, static_cast<std::size_t>(Phase::kCount)>> phase_sites_;

    /// Byte layout of one halo transfer of `rows` reserved rows: a 16-byte
    /// header (live row count), then column segments of `rows` entries.
    struct HaloLayout
    {
        int rows = 0;
        std::size_t x = 0, y = 0, z = 0, tag = 0, type = 0; ///< build columns
        std::size_t fx = 0, fy = 0, fz = 0;                 ///< reverse (force) columns
        std::size_t build_bytes = 0, forward_bytes = 0, reverse_bytes = 0;
        std::size_t bytes = 0; ///< blob size (widest direction)
    };
    /// One halo transfer (one src subdomain → one dst face neighbor), fixed
    /// by the grid; its device state is refreshed by every `build_halo`.
    struct HaloPlan
    {
        int src = 0, dst = 0, axis = 0;
        int mode = 0; ///< 0 low face, 1 high face, 2 either (dims == 2)
        HaloLayout layout;
        // src device
        int* idx = nullptr;                   ///< [src capacity] selected source rows
        int* selected = nullptr;              ///< [1] rows selected (may exceed reserve)
        char* blob_src = nullptr;             ///< forward send / reverse receive
        cudaEvent_t forward_copied = nullptr; ///< forward copy issued
        cudaEvent_t src_free = nullptr;       ///< blob_src no longer read
        // dst device
        int* landed = nullptr;                ///< [2] {first ghost row, rows}
        char* blob_dst = nullptr;             ///< forward receive / reverse send
        cudaEvent_t reverse_copied = nullptr; ///< reverse copy issued
        cudaEvent_t dst_free = nullptr;       ///< blob_dst no longer read
    };
    /// One migration channel (src → dst != src).
    struct MigrationChannel
    {
        char* send = nullptr;         ///< [src] packed leavers
        char* recv = nullptr;         ///< [dst] received copy
        int* landed = nullptr;        ///< [dst, 2] {first row, rows}
        cudaEvent_t copied = nullptr; ///< [src] copy issued
        cudaEvent_t free = nullptr;   ///< [dst] recv no longer read
    };

    void destroy_frames();
    void destroy_halo_plan();
    void destroy_force_engine();
    void destroy_bonded_maps();
    /// Create the grid's halo plans, each reserving `rows[p]` rows.
    void create_halo_plans_(const std::vector<int>& rows);
    /// Enqueue the halo build (no host synchronization).
    void issue_build_halo_(double cutoff);
    /// Device count words of `slot` read back (waits for that device).
    void read_counts_(int slot, int out[2]) const;
    /// Host counts of `slot` := its live device counts (setup only).
    void live_host_counts_(int slot);
    /// Host counts of `slot` := the launch bounds the loops use.
    void bound_host_counts_(int slot);
    /// Build the per-slot pair style over the published neighbor list and
    /// republish the device exclusion lists (setup only).
    void build_pairs_();
    [[nodiscard]] cudaStream_t stream_(int slot) const { return static_cast<cudaStream_t>(dm_.stream(slot)); }

    DeviceManager dm_;
    std::unique_ptr<SpatialGrid> grid_;
    std::vector<cuda::Frame> frames_; // per-slot device frame
    /// Per-slot device count words (see internal/multi_gpu_rows.cuh): {owned, owned+ghost,
    /// halo send snapshots per axis, migration keep count}.
    std::vector<int*> counts_;
    std::vector<HaloPlan> halo_plan_;
    double halo_cutoff_ = -1.0; ///< widest cutoff the plan reserves were sized for
    double ghost_headroom_ = 0.5;
    int n_global_ = 0;
    double box_L_[3] = {0, 0, 0}; // global orthorhombic box edge lengths

    // Migration (count() > 1), sized at partition.
    int migrate_rows_ = 0;                               ///< rows one channel carries
    std::vector<std::vector<MigrationChannel>> channel_; ///< [src][dst]
    std::vector<int*> owner_;                            ///< [capacity] owner slot of each row
    std::vector<int*> mig_idx_;                          ///< [capacity] selected leaver rows
    std::vector<int*> mig_sel_;                          ///< [count()] leavers per destination
    std::vector<int*> holes_;                            ///< [2 * capacity + 2] holes | fillers | counts
    std::vector<void*> scratch_;                         ///< CUB temp storage per slot
    std::vector<std::size_t> scratch_bytes_;

    // Cluster force engine (one per subdomain); built by setup_force_engine.
    std::vector<cuda::Context> ctx_;
    units::UnitSystem units_ = units::UnitSystem::lj();
    std::vector<std::unique_ptr<cuda::NeighborList>> nlist_;
    std::vector<std::unique_ptr<cuda::Pair>> pair_;
    std::vector<std::unique_ptr<cuda::KSpace>> kspace_; // reciprocal (optional)
    // Reused per-slot cell-sort scratch (no allocation in steady state).
    std::vector<std::unique_ptr<nlist::AtomCellSortBuffers>> sort_buf_;
    bool cell_sort_ = false; ///< sort owned atoms each reneighbor (setup choice)
    bool engine_ready_ = false;
    double force_cutoff_ = 0, force_skin_ = 0;

    // Cross-GPU bonded topology. `bonded_` is set by partition when the
    // system carries bonded topology. The tag→local maps are rebuilt each
    // reneighbor over the owned+ghost rows (sentinel keys past them).
    bool bonded_ = false;
    std::vector<std::int64_t*> tagmap_key_; ///< [capacity] sort keys in
    std::vector<std::int64_t*> tagmap_tag_; ///< [capacity] sorted tags
    std::vector<int*> tagmap_iota_;         ///< [capacity] 0..capacity-1
    std::vector<int*> tagmap_idx_;          ///< [capacity] row of each tag
    // Special-bonds exclusion lists, fixed stride maxspecial per row.
    std::vector<int*> excl_offsets_;  ///< [capacity + 1] i * maxspecial
    std::vector<int*> excl_partners_; ///< [capacity * maxspecial] row or -1
    std::vector<int*> excl_fill_;     ///< [capacity] ghost-row list lengths

    // Cross-GPU bonded force engine (one component per subdomain per type).
    std::vector<std::unique_ptr<cuda::Bond>> bond_;
    std::vector<std::unique_ptr<cuda::Angle>> angle_;
    std::vector<std::unique_ptr<cuda::Dihedral>> dihedral_;
    double bonded_energy_ = 0.0;
    bool special_bonds_ = false;
};

} // namespace md
} // namespace cuda
} // namespace ATV
