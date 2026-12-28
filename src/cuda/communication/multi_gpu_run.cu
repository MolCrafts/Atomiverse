/// @file cuda/communication/multi_gpu_run.cu
/// @brief MultiGpu forces and step loops: the per-subdomain force engine, the
///        brute-force pair oracle, reneighboring, the NVE runs and their
///        profile.

#include "atom_cell_sort.cuh"
#include "atomiverse/core/internal/environment.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/nvtx.cuh"
#include "atomiverse/cuda/dynamics/nve_limit.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "internal/multi_gpu_rows.cuh"

#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::md
{
using namespace internal; // multi_gpu_rows.cuh

// ── Profiling (enable_profiling) ─────────────────────────────────────────
//
// Each phase is bracketed on every device's compute stream by that device's
// EventRing: no device is synchronized for it (iron law 10); samples are
// harvested by non-blocking queries each step and after the run's final
// synchronization.

namespace
{

struct PhaseInfo
{
    const char* group; ///< "step" or "reneighbor"
    const char* name;
    ProfileCategory category;
};

constexpr PhaseInfo kPhaseInfo[] = {
    {"step", "vv_first", ProfileCategory::modify},
    {"step", "integrate_first", ProfileCategory::modify},
    {"step", "reneighbor", ProfileCategory::neigh},
    {"step", "forward_comm", ProfileCategory::comm},
    {"step", "force", ProfileCategory::pair},
    {"step", "compute_forces", ProfileCategory::pair},
    {"step", "vv_second", ProfileCategory::modify},
    {"step", "integrate_final", ProfileCategory::modify},
    {"reneighbor", "migrate", ProfileCategory::comm},
    {"reneighbor", "cell_sort", ProfileCategory::neigh},
    {"reneighbor", "build_halo", ProfileCategory::comm},
    {"reneighbor", "rebuild_bonded", ProfileCategory::bond},
    {"reneighbor", "nlist", ProfileCategory::neigh},
};

/// NVTX message of each phase ("multi_gpu/<group>/<name>"), registered once.
nvtx::String phase_message(std::size_t phase)
{
    static const auto messages = [] {
        std::array<nvtx::String, std::size(kPhaseInfo)> m{};
        for (std::size_t i = 0; i < m.size(); ++i)
            m[i] = nvtx::register_string(std::string("multi_gpu/") + kPhaseInfo[i].group + "/" + kPhaseInfo[i].name);
        return m;
    }();
    return messages[phase];
}

/// NVTX message of the step loop of a run and of its end-of-run wait.
nvtx::String run_message(bool retrieve)
{
    static const nvtx::String run = nvtx::register_string("multi_gpu/run");
    static const nvtx::String wait = nvtx::register_string("multi_gpu/retrieve");
    return retrieve ? wait : run;
}

} // namespace

class MultiGpu::PhaseScope
{
  public:
    PhaseScope(MultiGpu& mg, Phase phase)
        : mg_(mg), phase_(static_cast<std::size_t>(phase)), range_(phase_message(phase_), kPhaseInfo[phase_].category)
    {
        for (std::size_t s = 0; s < mg_.rings_.size(); ++s)
        {
            mg_.dm_.set_device(static_cast<int>(s));
            tickets_[s] = mg_.rings_[s]->begin(stream_(s), mg_.phase_sites_[s][phase_]);
        }
    }
    ~PhaseScope()
    {
        for (std::size_t s = 0; s < mg_.rings_.size(); ++s)
        {
            mg_.dm_.set_device(static_cast<int>(s));
            try
            {
                mg_.rings_[s]->end(tickets_[s], stream_(s));
            }
            catch (...) // NOLINT(bugprone-empty-catch): a destructor must not throw
            {
                // Left open: counted as dropped when the run is harvested.
            }
        }
    }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;

  private:
    [[nodiscard]] cudaStream_t stream_(std::size_t s) const { return mg_.stream_(static_cast<int>(s)); }
    MultiGpu& mg_;
    std::size_t phase_;
    nvtx::Range range_;
    std::array<EventRing::Ticket, kMaxProfiledDevices> tickets_{};
};

void MultiGpu::enable_profiling(ProfileLevel level)
{
    const int n = count();
    if (n > kMaxProfiledDevices)
    {
        throw std::length_error("MultiGpu::enable_profiling: " + std::to_string(n) +
                                " GPUs; a profiled run brackets at most " + std::to_string(kMaxProfiledDevices) +
                                " (profile a subset with MultiGpu(n_gpus))");
    }
    profile_.set_level(level);
    profile_.reset();
    phase_sites_.resize(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s)
    {
        for (std::size_t p = 0; p < std::size(kPhaseInfo); ++p)
        {
            phase_sites_[static_cast<std::size_t>(s)][p] =
                profile_.register_site(ProfileKey{"multi_gpu", kPhaseInfo[p].group, kPhaseInfo[p].category,
                                                  std::string(kPhaseInfo[p].name) + "@gpu" + std::to_string(s), ""});
        }
    }
    for (int s = 0; s < static_cast<int>(rings_.size()); ++s)
    {
        dm_.set_device(s);
        rings_[static_cast<std::size_t>(s)].reset();
    }
    rings_.clear();
    if (level < ProfileLevel::components)
        return;
    for (int s = 0; s < n; ++s)
    {
        dm_.set_device(s);
        rings_.push_back(std::make_unique<EventRing>());
        rings_.back()->init(profile_);
    }
}

void MultiGpu::open_profiled_run_()
{
    for (std::size_t s = 0; s < rings_.size(); ++s)
    {
        dm_.set_device(static_cast<int>(s));
        rings_[s]->mark_origin(stream_(static_cast<int>(s)));
    }
}

void MultiGpu::harvest_ready_(BigInt step)
{
    profile_.set_step(step);
    for (std::size_t s = 0; s < rings_.size(); ++s)
    {
        dm_.set_device(static_cast<int>(s));
        rings_[s]->harvest_ready();
    }
}

void MultiGpu::retrieve_run_(double seconds, BigInt steps)
{
    const nvtx::Range range(run_message(true), ProfileCategory::other);
    LocalInt ghosts = 0;
    for (int s = 0; s < count(); ++s)
    {
        dm_.set_device(s);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream_(s)));
        cuda::throw_if_force_fault(frames_[s]); // run-return boundary
        int c[2];
        read_counts_(s, c);
        ghosts += static_cast<LocalInt>(c[1] - c[0]);
    }
    if (rings_.empty())
        return;
    for (std::size_t s = 0; s < rings_.size(); ++s)
    {
        dm_.set_device(static_cast<int>(s));
        rings_[s]->harvest_all();
    }
    profile_.set_loop(seconds, steps, static_cast<LocalInt>(n_global_), ghosts);
}
namespace
{
// ── Brute-force LJ and velocity Verlet ──────────────────────────────────────

// Orthorhombic periodic cell of edge lengths L [Angstrom] (geometry precision).
cuda::Box make_ortho_box(const double L[3])
{
    const geom_t cell[9] = {L[0], 0, 0, 0, L[1], 0, 0, 0, L[2]};
    cuda::Box box{};
    box.assign_cell(cell);
    return box;
}

// Brute-force LJ 12-6 force on owned atoms [0,owned) from owned+ghost
// [0,all), global-box min-image. Each owned atom's force is complete because
// the halo supplied all cross-boundary neighbors as ghosts. Pair math in
// force_t on the primary coordinates; the result overwrites the fixed-point
// slot.
__global__ void lj_bf_kernel(const pos_t* __restrict__ x, const pos_t* __restrict__ y, const pos_t* __restrict__ z,
                             fixed_t* __restrict__ fx, fixed_t* __restrict__ fy, fixed_t* __restrict__ fz,
                             ForceFault* fault, const int* c, int rows, cuda::Box box_arg, force_t eps, force_t sig_sq,
                             force_t cut_sq, force_t min_sq)
{
    const auto box = box_arg.current().as<force_t>();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_local = c[kOwned];
    const int n_all = c[kAll];
    if (i >= rows || i >= n_local)
        return;
    force_t xi = x[i];
    force_t yi = y[i];
    force_t zi = z[i];
    force_t fxi = 0;
    force_t fyi = 0;
    force_t fzi = 0;
    for (int j = 0; j < n_all; ++j)
    {
        if (j == i)
            continue;
        force_t dx = static_cast<force_t>(x[j]) - xi;
        force_t dy = static_cast<force_t>(y[j]) - yi;
        force_t dz = static_cast<force_t>(z[j]) - zi;
        box.min_image(dx, dy, dz);
        force_t r2 = dx * dx + dy * dy + dz * dz;
        if (r2 >= cut_sq || r2 < min_sq)
            continue;
        force_t inv = static_cast<force_t>(1) / r2;
        force_t s2 = sig_sq * inv;
        force_t s6 = s2 * s2 * s2;
        force_t s12 = s6 * s6;
        force_t fr = static_cast<force_t>(24) * eps * (static_cast<force_t>(2) * s12 - s6) * inv;
        fxi += -fr * dx;
        fyi += -fr * dy;
        fzi += -fr * dz;
    }
    store_force(fx, i, fxi, fault);
    store_force(fy, i, fyi, fault);
    store_force(fz, i, fzi, fault);
}

// Velocity-Verlet first half: v += 0.5*dt*(f/m); x += dt*v (owned only).
// Integration in mixed_t: positions reconstructed from primary + correction
// and split again, forces decoded from fixed point; a faulted force is never
// consumed (the first refusing launch stamps step and tag).
__global__ void vv_first(pos_t* __restrict__ x, pos_t* __restrict__ y, pos_t* __restrict__ z, pos_t* __restrict__ xc,
                         pos_t* __restrict__ yc, pos_t* __restrict__ zc, mixed_t* __restrict__ vx,
                         mixed_t* __restrict__ vy, mixed_t* __restrict__ vz, const fixed_t* __restrict__ fx,
                         const fixed_t* __restrict__ fy, const fixed_t* __restrict__ fz,
                         const mixed_t* __restrict__ mass, ForceFault* fault, const std::int64_t* __restrict__ tag,
                         long long step, const int* c, int rows, mixed_t dt, mixed_t ftm2v)
{
    if (!forces_consumable(fault, tag, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows || i >= c[kOwned])
        return;
    mixed_t inv_m = static_cast<mixed_t>(1) / mass[i];
    mixed_t h = static_cast<mixed_t>(0.5) * dt * ftm2v * inv_m;
    const mixed_t ux = vx[i] + h * decode_force<mixed_t>(fx[i]);
    const mixed_t uy = vy[i] + h * decode_force<mixed_t>(fy[i]);
    const mixed_t uz = vz[i] + h * decode_force<mixed_t>(fz[i]);
    vx[i] = ux;
    vy[i] = uy;
    vz[i] = uz;
    store_position(x, xc, i, load_position(x, xc, i) + dt * ux);
    store_position(y, yc, i, load_position(y, yc, i) + dt * uy);
    store_position(z, zc, i, load_position(z, zc, i) + dt * uz);
}
// Velocity-Verlet second half: v += 0.5*dt*(f/m) (owned only).
__global__ void vv_second(mixed_t* __restrict__ vx, mixed_t* __restrict__ vy, mixed_t* __restrict__ vz,
                          const fixed_t* __restrict__ fx, const fixed_t* __restrict__ fy,
                          const fixed_t* __restrict__ fz, const mixed_t* __restrict__ mass, ForceFault* fault,
                          const std::int64_t* __restrict__ tag, long long step, const int* c, int rows, mixed_t dt,
                          mixed_t ftm2v)
{
    if (!forces_consumable(fault, tag, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows || i >= c[kOwned])
        return;
    mixed_t h = static_cast<mixed_t>(0.5) * dt * ftm2v / mass[i];
    vx[i] += h * decode_force<mixed_t>(fx[i]);
    vy[i] += h * decode_force<mixed_t>(fy[i]);
    vz[i] += h * decode_force<mixed_t>(fz[i]);
}

} // namespace

// ── Brute-force LJ oracle and NVE ───────────────────────────────────────────

void MultiGpu::compute_lj_bruteforce(double cutoff, double epsilon, double sigma)
{
    const cuda::Box box = make_ortho_box(box_L_);
    const force_t cut_sq = static_cast<force_t>(cutoff) * static_cast<force_t>(cutoff);
    const force_t sig_sq = static_cast<force_t>(sigma) * static_cast<force_t>(sigma);
    const auto min_sq = static_cast<force_t>(1e-6);
    for (int s = 0; s < count(); ++s)
    {
        auto& F = frames_[s];
        dm_.set_device(s);
        auto& a = F.atoms;
        lj_bf_kernel<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(
            a.x, a.y, a.z, a.fx, a.fy, a.fz, F.force_fault, counts_[s], F.n_local_, box, static_cast<force_t>(epsilon),
            sig_sq, cut_sq, min_sq);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void MultiGpu::run_nve(int steps, double dt, double cutoff, double epsilon, double sigma)
{
    build_halo(cutoff);
    compute_lj_bruteforce(cutoff, epsilon, sigma);
    const auto dtr = static_cast<mixed_t>(dt);
    const auto ftm2v = static_cast<mixed_t>(units_.velocity_impulse.scale());
    const auto t0 = std::chrono::steady_clock::now();
    {
        const nvtx::Range range(run_message(false), ProfileCategory::other);
        for (int step = 0; step < steps; ++step)
        {
            for (int s = 0; s < count(); ++s)
            {
                auto& F = frames_[s];
                dm_.set_device(s);
                auto& a = F.atoms;
                vv_first<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(
                    a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass,
                    F.force_fault, a.tag, step, counts_[s], F.n_local_, dtr, ftm2v);
                ATV_CUDA_CHECK(cudaGetLastError());
            }
            build_halo(cutoff);
            compute_lj_bruteforce(cutoff, epsilon, sigma);
            for (int s = 0; s < count(); ++s)
            {
                auto& F = frames_[s];
                dm_.set_device(s);
                auto& a = F.atoms;
                vv_second<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass,
                                                                             F.force_fault, a.tag, step, counts_[s],
                                                                             F.n_local_, dtr, ftm2v);
                ATV_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    retrieve_run_(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), steps);
}

// ── Cluster neighbor-list force path ──────────────────────────────────────

void MultiGpu::destroy_force_engine()
{
    for (int s = 0; s < static_cast<int>(nlist_.size()); ++s)
    {
        dm_.set_device(s);
        cudaDeviceSynchronize();
        cuda::DestroyContext dc{ctx_[s], frames_[s]};
        if (pair_[s])
            pair_[s]->destroy(dc);
        if (nlist_[s])
            nlist_[s]->destroy(dc);
    }
    for (int s = 0; s < static_cast<int>(bond_.size()); ++s)
    {
        if (s >= static_cast<int>(ctx_.size()))
            continue;
        dm_.set_device(s);
        cuda::DestroyContext dc{ctx_[s], frames_[s]};
        if (bond_[s])
            bond_[s]->destroy(dc);
        if (s < static_cast<int>(angle_.size()) && angle_[s])
            angle_[s]->destroy(dc);
        if (s < static_cast<int>(dihedral_.size()) && dihedral_[s])
            dihedral_[s]->destroy(dc);
    }
    for (int s = 0; s < static_cast<int>(kspace_.size()); ++s)
    {
        if (s >= static_cast<int>(ctx_.size()) || !kspace_[s])
            continue;
        dm_.set_device(s);
        cuda::DestroyContext dc{ctx_[s], frames_[s]};
        kspace_[s]->destroy(dc);
    }
    for (int s = 0; s < static_cast<int>(excl_offsets_.size()); ++s)
    {
        dm_.set_device(s);
        cudaFree(excl_offsets_[s]);
        cudaFree(excl_partners_[s]);
        cudaFree(excl_fill_[s]);
    }
    excl_offsets_.clear();
    excl_partners_.clear();
    excl_fill_.clear();
    nlist_.clear();
    pair_.clear();
    kspace_.clear();
    bond_.clear();
    angle_.clear();
    dihedral_.clear();
    ctx_.clear();
    special_bonds_ = false;
    engine_ready_ = false;
}

void MultiGpu::build_pairs_()
{
    const int N = count();
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        live_host_counts_(s);
        cuda::BuildContext bc{ctx_[s], frames_[s]};
        pair_[s]->build(bc);
        bound_host_counts_(s);
        if (special_bonds_)
        {
            // The device exclusion lists (rebuilt with the bonded tuples)
            // replace the pair style's build-time host lists.
            ctx_[s].md.excl_offsets = excl_offsets_[s];
            ctx_[s].md.excl_partners = excl_partners_[s];
            ctx_[s].md.s_excl = 0.0;
            ctx_[s].md.exclusions_baked = false;
        }
    }
}

void MultiGpu::setup_force_engine(double cutoff, double epsilon, double sigma, std::optional<double> skin,
                                  const PairFactory& pair_factory)
{
    destroy_force_engine();
    const int N = count();
    force_cutoff_ = cutoff;
    force_skin_ = skin.value_or(0.3 * cutoff);
    const cuda::Box box = make_ortho_box(box_L_);
    ctx_.resize(N);
    nlist_.resize(N);
    pair_.resize(N);
    kspace_.resize(N); // optional reciprocal-space family (set_kspace fills it)
    // Default pair factory: LJ with the per-step vflag gated off (the NVE
    // loops never consume the pair virial).
    auto default_pair = [epsilon, sigma, cutoff]() -> std::unique_ptr<cuda::Pair> {
        auto p = std::make_unique<cuda::PairLJCut>(epsilon, sigma, cutoff);
        p->set_compute_stress(false);
        return p;
    };
    for (int s = 0; s < N; ++s)
    {
        ctx_[s].units = units_;
        ctx_[s].stream = dm_.stream(s);
        ctx_[s].defer_stream = dm_.defer_stream(s);
        ctx_[s].host_box = box;
        ctx_[s].md.pair_list = nullptr;
        nlist_[s] = std::make_unique<cuda::NeighborList>(cutoff, force_skin_);
        // This driver owns the rebuild cadence (rebuild_issue each
        // reneighbor); the per-step skin gate would false-fire on ghost rows.
        nlist_[s]->set_rebuild_on_request(true);
        pair_[s] = pair_factory ? pair_factory() : default_pair();
    }
    // The halo over cutoff + skin (sizing its reserves), then the neighbor
    // list over the live owned+ghost rows: its build measures the cluster
    // pair reserve, sized for every reserved row (count() > 1).
    build_halo(force_cutoff_ + force_skin_);
    int max_owned = 0;
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        live_host_counts_(s);
        max_owned = std::max(max_owned, frames_[s].n_local_);
        if (N > 1)
            frames_[s].n_atoms_ = frames_[s].capacity_;
        cuda::BuildContext bc{ctx_[s], frames_[s]};
        nlist_[s]->build(bc);
        bound_host_counts_(s);
    }
    build_pairs_();
    // Cell-sort the owned atoms each reneighbor when the largest subdomain
    // is past the uncoalesced-build cliff (~8M+ owned atoms/GPU; small
    // systems only pay for the sort). AV_CELL_SORT_FORCE exercises the sort
    // on small frames; AV_CELL_SORT_OFF is the A/B kill switch.
    constexpr int kCellSortMinOwned = 2'000'000;
    cell_sort_ = N > 1 && ATV::detail::environment("AV_CELL_SORT_OFF") == nullptr &&
                 (max_owned >= kCellSortMinOwned || ATV::detail::environment("AV_CELL_SORT_FORCE") != nullptr);
    sort_buf_.clear();
    if (cell_sort_)
    {
        for (int s = 0; s < N; ++s)
            sort_buf_.push_back(std::make_unique<nlist::AtomCellSortBuffers>());
    }
    synchronize();
    engine_ready_ = true;
}

void MultiGpu::set_kspace(const KSpaceFactory& kspace_factory)
{
    const int N = count();
    if (!engine_ready_ || static_cast<int>(kspace_.size()) != N)
        throw std::runtime_error("MultiGpu::set_kspace: call setup_force_engine first");
    if (!kspace_factory)
        return;
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        kspace_[s] = kspace_factory();
        cuda::BuildContext bc{ctx_[s], frames_[s]};
        kspace_[s]->build(bc);
    }
}

// ── Combined force, reneighbor and the step loops ───────────────────────────

void MultiGpu::compute_forces(bool read_energy)
{
    const int N = count();
    if (!engine_ready_ || static_cast<int>(bond_.size()) != N)
        throw std::runtime_error("MultiGpu::compute_forces: call setup_force_engine + setup_bonded");
    for (int s = 0; s < N; ++s)
    {
        auto& F = frames_[s];
        dm_.set_device(s);
        auto* const st = stream_(s);
        // Pair writes owned rows (full), bonded deposits on owned + ghost
        // rows, then one reverse_comm brings the ghost deposits home.
        const auto rows = static_cast<std::size_t>(F.n_atoms_);
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.scalars, 0, sizeof(SystemScalars), st));
        cuda::LaunchContext lc{ctx_[s], F};
        // The list was rebuilt by reneighbor(); this launch republishes it
        // and its live cluster positions (ghosts included, landed in stream
        // order by forward_comm).
        nlist_[s]->launch(lc);
        // Pair force over OWNED rows only (the tile engine stops at the
        // device owned count): a ghost pair row would double onto its owner
        // in reverse_comm and double-count cross-boundary energy.
        pair_[s]->launch(lc);
        bond_[s]->launch(lc);
        if (angle_[s])
            angle_[s]->launch(lc);
        if (dihedral_[s])
            dihedral_[s]->launch(lc);
        // Reciprocal-space (order: pair → bonded → kspace).
        if (kspace_[s])
            kspace_[s]->launch(lc);
    }
    reverse_comm();
    if (read_energy)
    {
        acc_t energy = 0; // total PE (pair + bonded), summed across GPUs
        for (int s = 0; s < N; ++s)
        {
            dm_.set_device(s);
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream_(s)));
            cuda::throw_if_force_fault(frames_[s]);
            SystemScalars sc{};
            ATV_CUDA_CHECK(cudaMemcpy(&sc, frames_[s].scalars, sizeof(SystemScalars), cudaMemcpyDeviceToHost));
            energy += static_cast<acc_t>(sc.energy);
        }
        bonded_energy_ = energy;
    }
}

void MultiGpu::reneighbor()
{
    if (!engine_ready_)
        throw std::runtime_error("MultiGpu::reneighbor: call setup_force_engine first");
    auto timed = [&](Phase phase, auto&& fn) {
        const PhaseScope scope(*this, phase);
        fn();
    };
    // Atoms that drifted out of their subdomain change owner GPU first, THEN
    // the halo is rebuilt around the updated owned sets. No device drains:
    // each device reads only its own rows; the copies carry the rest.
    timed(Phase::migrate, [&] { migrate(); });
    // Cell-sort each subdomain's OWNED atoms by neighbor-grid cell so a
    // warp's atoms share cells (coalesces the cluster build and the force
    // gather at large per-GPU counts). Before build_halo, so the halo plan,
    // tag maps and tuples all see the sorted rows. Grid dims mirror the
    // neighbor binning: binsize = 0.5*(cutoff+skin), dims = max(3, L/binsize).
    if (cell_sort_)
    {
        timed(Phase::cell_sort, [&] {
            const double binsize = 0.5 * (force_cutoff_ + force_skin_);
            const int dx = std::max(3, static_cast<int>(box_L_[0] / binsize));
            const int dy = std::max(3, static_cast<int>(box_L_[1] / binsize));
            const int dz = std::max(3, static_cast<int>(box_L_[2] / binsize));
            for (int s = 0; s < count(); ++s)
            {
                dm_.set_device(s);
                nlist::cell_sort_owned(frames_[s], box_L_[0], box_L_[1], box_L_[2], dx, dy, dz,
                                       /*periodic=*/true, *sort_buf_[s], stream_(s));
            }
        });
    }
    // Halo over cutoff+skin so ghosts cover the skin region — no
    // cross-boundary neighbor can appear before the next reneighbor.
    timed(Phase::build_halo, [&] { build_halo(force_cutoff_ + force_skin_); });
    // Resolve cross-GPU bonded tuples (and exclusions) against the fresh
    // owned+ghost rows.
    timed(Phase::rebuild_bonded, [&] { rebuild_bonded_tuples(); });
    // Every subdomain's neighbor list rebuilds concurrently: nothing is read
    // back (rows past the device count are pads; an outgrown CSR reserve is
    // a device fault).
    const PhaseScope nlist_scope(*this, Phase::nlist);
    for (int s = 0; s < count(); ++s)
    {
        dm_.set_device(s);
        cuda::LaunchContext lc{ctx_[s], frames_[s], 0, 0};
        nlist_[s]->rebuild_issue(lc);
    }
}

void MultiGpu::compute_lj_nlist()
{
    if (!engine_ready_)
        throw std::runtime_error("MultiGpu::compute_lj_nlist: call setup_force_engine + reneighbor");
    for (int s = 0; s < count(); ++s)
    {
        auto& F = frames_[s];
        dm_.set_device(s);
        auto* const st = stream_(s);
        // The force kernel accumulates (fx[i] += ...), so zero first. Ghost
        // rows stay zero (owned-row pair force).
        const auto rows = static_cast<std::size_t>(F.n_atoms_);
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        cuda::LaunchContext lc{ctx_[s], F};
        nlist_[s]->launch(lc); // republish the pair list
        pair_[s]->launch(lc);
    }
}

void MultiGpu::run_nve_nlist(int steps, double dt, double cutoff, double epsilon, double sigma,
                             std::optional<double> skin, int reneigh_every)
{
    setup_force_engine(cutoff, epsilon, sigma, skin);
    reneighbor();
    compute_lj_nlist();
    const auto dtr = static_cast<mixed_t>(dt);
    reneigh_every = std::max(reneigh_every, 1);
    auto timed = [&](Phase phase, auto&& fn) {
        const PhaseScope scope(*this, phase);
        fn();
    };
    const auto t0 = std::chrono::steady_clock::now();
    open_profiled_run_();
    {
        const nvtx::Range range(run_message(false), ProfileCategory::other);
        for (int step = 0; step < steps; ++step)
        {
            harvest_ready_(step);
            // Integrate on the device stream (the force kernels' stream:
            // forces are stream-ordered into the half-kick, no host wait).
            timed(Phase::vv_first, [&] {
                for (int s = 0; s < count(); ++s)
                {
                    auto& F = frames_[s];
                    dm_.set_device(s);
                    auto& a = F.atoms;
                    vv_first<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(
                        a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass,
                        F.force_fault, a.tag, step, counts_[s], F.n_local_, dtr,
                        static_cast<mixed_t>(ctx_[s].units.velocity_impulse.scale()));
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            });
            if ((step + 1) % reneigh_every == 0)
            {
                timed(Phase::reneighbor, [&] { reneighbor(); });
            }
            else
            {
                timed(Phase::forward_comm, [&] { forward_comm(); });
            }
            timed(Phase::force, [&] { compute_lj_nlist(); });
            timed(Phase::vv_second, [&] {
                for (int s = 0; s < count(); ++s)
                {
                    auto& F = frames_[s];
                    dm_.set_device(s);
                    auto& a = F.atoms;
                    vv_second<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(
                        a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass, F.force_fault, a.tag, step, counts_[s], F.n_local_,
                        dtr, static_cast<mixed_t>(ctx_[s].units.velocity_impulse.scale()));
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            });
        }
    }
    retrieve_run_(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), steps);
}

void MultiGpu::run_nve_pe(int steps, double dt, int reneigh_every)
{
    if (!engine_ready_ || bond_.empty())
    {
        throw std::runtime_error("MultiGpu::run_nve_pe: call "
                                 "setup_force_engine + setup_bonded first");
    }
    reneighbor();                          // migrate + halo + re-materialize topology + nlist
    compute_forces(/*read_energy=*/false); // initial pair + bonded force
    const auto dtw = static_cast<mixed_t>(dt);
    // The MSU PE stage-1 deck integrates the UNRELAXED amorphous start-state
    // with a per-step displacement cap that tames the severe initial atom
    // overlap (plain velocity Verlet diverges within a few steps there). Unit:
    // Å.
    constexpr auto kNveLimitXmax = static_cast<mixed_t>(0.05);
    reneigh_every = std::max(reneigh_every, 1);
    auto timed = [&](Phase phase, auto&& fn) {
        const PhaseScope scope(*this, phase);
        fn();
    };
    const auto t0 = std::chrono::steady_clock::now();
    open_profiled_run_();
    {
        const nvtx::Range range(run_message(false), ProfileCategory::other);
        for (int step = 0; step < steps; ++step)
        {
            harvest_ready_(step);
            timed(Phase::integrate_first, [&] {
                for (int s = 0; s < count(); ++s)
                {
                    dm_.set_device(s);
                    // Rows stop at the frame's device owned count.
                    launch_nve_limit_initial(frames_[s], frames_[s].n_local_, ctx_[s].host_box, dtw,
                                             static_cast<mixed_t>(ctx_[s].units.velocity_impulse.scale()),
                                             kNveLimitXmax, step, stream_(s));
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            });
            if ((step + 1) % reneigh_every == 0)
            {
                timed(Phase::reneighbor, [&] { reneighbor(); });
            }
            else
            {
                timed(Phase::forward_comm, [&] { forward_comm(); });
            }
            timed(Phase::compute_forces, [&] { compute_forces(/*read_energy=*/false); });
            timed(Phase::integrate_final, [&] {
                for (int s = 0; s < count(); ++s)
                {
                    dm_.set_device(s);
                    // Owned forces are final after reverse_comm's adds, which
                    // precede this launch on the same stream.
                    launch_nve_limit_final(frames_[s], frames_[s].n_local_, dtw,
                                           static_cast<mixed_t>(ctx_[s].units.velocity_impulse.scale()), kNveLimitXmax,
                                           step, stream_(s));
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            });
        }
    }
    retrieve_run_(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), steps);
}

} // namespace ATV::cuda::md
