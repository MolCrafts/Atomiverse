/// @file cuda/communication/multi_gpu.cu
/// @brief MultiGpu orchestrator: partition / gather, halo, migration, the
///        per-subdomain force engine and the NVE step loops, with every
///        count the device decides kept on the device (iron law 10).

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/allocation.cuh"

#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/nvtx.cuh"

#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/dynamics/nve_limit.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"
// Concrete force styles built by the default factories (the header now carries
// only the abstract bases — Pair/Bond/Angle/Dihedral/KSpace).
#include "atom_cell_sort.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::md
{

#define CKM(x)                                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess)                                                                                         \
            throw std::runtime_error(std::string("MultiGpu CUDA: ") + #x + ": " + cudaGetErrorString(e_));             \
    } while (0)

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
        CKM(cudaStreamSynchronize(stream_(s)));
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

constexpr int kBlock = 256;
int blocks_for(long long n) { return n > 0 ? static_cast<int>((n + kBlock - 1) / kBlock) : 1; }
// Column segments start on the widest element of a row: the FP64 force words
// are 16 byte aligned.
std::size_t align_segment(std::size_t bytes)
{
    static_assert(alignof(fixed_t) <= 16);
    return (bytes + 15) & ~static_cast<std::size_t>(15);
}
constexpr std::size_t kHeaderBytes = 16; // live row count, padded

// Device count words of one subdomain (MultiGpu::counts_).
constexpr int kOwned = 0; // owned rows [0, owned)
constexpr int kAll = 1;   // owned + ghost rows
constexpr int kSend = 2;  // kSend + axis: sendable rows at that axis' start
constexpr int kKeep = 5;  // migration: owned rows that stay
constexpr int kCountWords = 8;

// A reserve a transfer or a subdomain outgrew: freezes the run.
__device__ void raise_reserve_fault(ForceFault* fault, long long required)
{
    if (fault == nullptr)
        return;
    atomicMax(&fault->required, required);
    atomicOr(&fault->kinds, ForceFault::kDomainReserve);
}

__device__ int header_rows(const char* blob) { return *reinterpret_cast<const int*>(blob); }

__global__ void reset_ghosts_k(int* c) { c[kAll] = c[kOwned]; }

__global__ void snapshot_send_k(int* c, int axis) { c[kSend + axis] = c[kAll]; }

// Select rows below the axis' sendable snapshot within cutoff of a subdomain
// boundary along the axis. mode 0: near the low boundary, 1: near the high
// one, 2: near EITHER, sent once (both face-neighbors are the same GPU,
// dims == 2: one raw-position ghost serves every periodic image under the
// min-image force kernels, so a second copy would double its force).
// Selection reads the primary (force-path) coordinate.
struct NearFace
{
    const pos_t* coordinate;
    const int* sendable;
    double low, high, cutoff;
    int mode;
    __device__ bool operator()(int i) const
    {
        if (i >= *sendable)
            return false;
        const pos_t q = coordinate[i];
        const bool near_low = q < low + cutoff;
        const bool near_high = q > high - cutoff;
        return mode == 0 ? near_low : mode == 1 ? near_high : near_low || near_high;
    }
};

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

// ── Cross-GPU bonded re-materialization ─────────────────────────────────────
// Sort keys of the tag map: the live rows' tags, the largest key past them
// (no tag equals it), so the sorted map covers every reserved row.
__global__ void tag_keys_k(const std::int64_t* __restrict__ tag, const int* c, int capacity,
                           std::int64_t* __restrict__ key, int* __restrict__ iota)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity)
        return;
    key[i] = i < c[kAll] ? tag[i] : LLONG_MAX;
    iota[i] = i;
}

// Resolve a global tag to a local row by binary search over the sorted
// (tag → local-index) map. -1 if absent.
__device__ inline int resolve_tag_bsearch(const std::int64_t* __restrict__ st, const int* __restrict__ si, int n,
                                          std::int64_t tag)
{
    const auto* const found = thrust::lower_bound(thrust::seq, st, st + n, tag);
    return found != st + n && *found == tag ? si[found - st] : -1;
}

// One thread per owned atom (the first bond endpoint). Emit (i_local,
// j_local, type) into the flat BondList, resolving the partner tag to a local
// row (owned or ghost). A missing partner raises ForceFault::kHalo.
__global__ __launch_bounds__(256, 4) void rematerialize_bonds_k(
    const int* __restrict__ num_bond, const std::int64_t* __restrict__ bond_atom, const int* __restrict__ bond_type,
    int MB, const int* c, int capacity, const std::int64_t* __restrict__ st, const int* __restrict__ si,
    int* __restrict__ oi, int* __restrict__ oj, int* __restrict__ ot, int* __restrict__ counter, ForceFault* fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || i >= c[kOwned])
        return;
    const int nb = num_bond[i];
    for (int m = 0; m < nb; ++m)
    {
        const int j = resolve_tag_bsearch(st, si, capacity, bond_atom[i * MB + m]);
        if (j < 0)
        {
            raise_force_fault(fault, ForceFault::kHalo, i);
            continue;
        }
        const int slot = atomicAdd(counter, 1);
        oi[slot] = i;
        oj[slot] = j;
        ot[slot] = bond_type[i * MB + m];
    }
}

// One thread per owned center atom (angle owner). angle_atom(j, 2m+0/1) hold
// the i- and k-partner tags.
__global__ __launch_bounds__(256, 4) void rematerialize_angles_k(
    const int* __restrict__ num_angle, const std::int64_t* __restrict__ angle_atom, const int* __restrict__ angle_type,
    int MA, const int* c, int capacity, const std::int64_t* __restrict__ st, const int* __restrict__ si,
    int* __restrict__ oi, int* __restrict__ oj, int* __restrict__ ok, int* __restrict__ ot, int* __restrict__ counter,
    ForceFault* fault)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= capacity || j >= c[kOwned])
        return;
    const int na = num_angle[j];
    for (int m = 0; m < na; ++m)
    {
        const int ai = resolve_tag_bsearch(st, si, capacity, angle_atom[j * 2 * MA + 2 * m]);
        const int ak = resolve_tag_bsearch(st, si, capacity, angle_atom[j * 2 * MA + 2 * m + 1]);
        if (ai < 0 || ak < 0)
        {
            raise_force_fault(fault, ForceFault::kHalo, j);
            continue;
        }
        const int slot = atomicAdd(counter, 1);
        oi[slot] = ai;
        oj[slot] = j;
        ok[slot] = ak;
        ot[slot] = angle_type[j * MA + m];
    }
}

// One thread per owned atom-2 (dihedral owner). dihedral_atom(j, 3m+0/1/2)
// hold the i-, k-, l-partner tags. No __launch_bounds__: three binary
// searches + five stores exceed what (256,4) permits on sm_90/CUDA 13.
__global__ void rematerialize_dihedrals_k(const int* __restrict__ num_dihedral,
                                          const std::int64_t* __restrict__ dihedral_atom,
                                          const int* __restrict__ dihedral_type, int MD, const int* c, int capacity,
                                          const std::int64_t* __restrict__ st, const int* __restrict__ si,
                                          int* __restrict__ oi, int* __restrict__ oj, int* __restrict__ ok,
                                          int* __restrict__ ol, int* __restrict__ ot, int* __restrict__ counter,
                                          ForceFault* fault)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= capacity || j >= c[kOwned])
        return;
    const int nd = num_dihedral[j];
    for (int m = 0; m < nd; ++m)
    {
        const int di = resolve_tag_bsearch(st, si, capacity, dihedral_atom[j * 3 * MD + 3 * m]);
        const int dk = resolve_tag_bsearch(st, si, capacity, dihedral_atom[j * 3 * MD + 3 * m + 1]);
        const int dl = resolve_tag_bsearch(st, si, capacity, dihedral_atom[j * 3 * MD + 3 * m + 2]);
        if (di < 0 || dk < 0 || dl < 0)
        {
            raise_force_fault(fault, ForceFault::kHalo, j);
            continue;
        }
        const int slot = atomicAdd(counter, 1);
        oi[slot] = di;
        oj[slot] = j;
        ok[slot] = dk;
        ol[slot] = dl;
        ot[slot] = dihedral_type[j * MD + m];
    }
}

// Special-bonds exclusion list of every row, fixed stride MS: an owned row
// lists the local rows of its 1-2/1-3/1-4 partners (all fully excluded), a
// partner absent from the rows (or the row itself) and every unused entry is
// -1, which the neighbor list's mask baking skips. Ghost rows are left empty
// here, with their append counts zeroed, for ghost_exclusions_k.
__global__ void special_exclusions_k(const int* __restrict__ nspecial, const std::int64_t* __restrict__ special, int MS,
                                     const int* c, int capacity, const std::int64_t* __restrict__ st,
                                     const int* __restrict__ si, int* __restrict__ partners,
                                     int* __restrict__ ghost_fill)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity)
        return;
    ghost_fill[i] = 0;
    int n14 = 0;
    if (i < c[kOwned])
    {
        auto clamp = [MS](int v) { return v < 0 ? 0 : (v > MS ? MS : v); };
        const int n12 = clamp(nspecial[i * 3 + 0]);
        const int n13 = max(n12, clamp(nspecial[i * 3 + 1]));
        n14 = max(n13, clamp(nspecial[i * 3 + 2]));
    }
    for (int t = 0; t < MS; ++t)
    {
        int j = -1;
        if (t < n14)
        {
            j = resolve_tag_bsearch(st, si, capacity, special[i * MS + t]);
            if (j == i)
                j = -1;
        }
        partners[i * MS + t] = j;
    }
}

// The cluster tiles hold each pair once (upper triangle), in the row of the
// lower cluster, and the baking clears a pair's bit from the lists of THAT
// row's atoms. A ghost in a lower cluster than its owned special partner
// therefore must list the partner too, or the pair stays live. A ghost's
// topology is on its owner, but the relation is symmetric: the owned rows
// that list a ghost are exactly its partners here (ghost-ghost pairs take no
// force and no energy). One thread per owned row appends itself to each ghost
// partner's list; the order of a list is free (bits are cleared). Run after
// special_exclusions_k on the same stream.
__global__ void ghost_exclusions_k(int MS, const int* c, int capacity, int* __restrict__ partners,
                                   int* __restrict__ ghost_fill, ForceFault* fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= capacity || i >= c[kOwned])
        return;
    const int owned = c[kOwned];
    for (int t = 0; t < MS; ++t)
    {
        const int j = partners[i * MS + t];
        if (j < owned)
            continue; // unused entry (-1) or an owned partner (lists i itself)
        const int slot = atomicAdd(ghost_fill + j, 1);
        // A symmetric special list never gives a ghost more than MS owned
        // partners; more is a corrupt list, not a reserve to widen.
        if (slot >= MS)
        {
            raise_force_fault(fault, ForceFault::kHalo, i);
            continue;
        }
        partners[j * MS + slot] = i;
    }
}

__global__ void stride_offsets_k(int* offsets, int rows, int stride)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= rows)
        offsets[i] = i * stride;
}

// ── Migration ───────────────────────────────────────────────────────────────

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

struct OwnerIs
{
    const int* owner;
    int slot;
    __device__ bool operator()(int i) const { return owner[i] == slot; }
};
// Leavers inside the kept prefix: the rows a tail keeper fills.
struct HoleOf
{
    const int* owner;
    const int* c;
    int slot;
    __device__ bool operator()(int i) const { return i < c[kKeep] && owner[i] != slot; }
};
// Keepers past the kept prefix: they move into the holes.
struct FillerOf
{
    const int* owner;
    const int* c;
    int slot;
    __device__ bool operator()(int i) const { return i >= c[kKeep] && i < c[kOwned] && owner[i] == slot; }
};

// Every per-atom column migration moves (null: absent in this build).
struct MigCols
{
    pos_t *x, *y, *z, *xc, *yc, *zc;
    mixed_t *vx, *vy, *vz, *mass;
    fixed_t *fx, *fy, *fz;
    force_t* charge;
    int* type;
    std::int64_t* tag;
    ImageInt* image;
    int *num_bond, *bond_type, *num_angle, *angle_type, *num_dihedral, *dihedral_type, *nspecial;
    std::int64_t *bond_atom, *angle_atom, *dihedral_atom, *special;
    int MB, MA, MD, MS;
};

MigCols columns_of(const cuda::Frame& f)
{
    const auto& a = f.atoms;
    return MigCols{a.x,
                   a.y,
                   a.z,
                   a.x_corr,
                   a.y_corr,
                   a.z_corr,
                   a.vx,
                   a.vy,
                   a.vz,
                   a.mass,
                   a.fx,
                   a.fy,
                   a.fz,
                   a.charge,
                   a.type,
                   a.tag,
                   a.image,
                   a.num_bond,
                   a.bond_type,
                   a.num_angle,
                   a.angle_type,
                   a.num_dihedral,
                   a.dihedral_type,
                   a.nspecial,
                   a.bond_atom,
                   a.angle_atom,
                   a.dihedral_atom,
                   a.special,
                   a.bond_per_atom,
                   a.angle_per_atom,
                   a.dihedral_per_atom,
                   a.maxspecial};
}

// X(column, pointer, width) over every migrated column.
#define ATV_MIG_COLUMNS(X, c)                                                                                          \
    X(0, (c).x, 1)                                                                                                     \
    X(1, (c).y, 1)                                                                                                     \
    X(2, (c).z, 1)                                                                                                     \
    X(3, (c).xc, 1)                                                                                                    \
    X(4, (c).yc, 1)                                                                                                    \
    X(5, (c).zc, 1)                                                                                                    \
    X(6, (c).vx, 1)                                                                                                    \
    X(7, (c).vy, 1)                                                                                                    \
    X(8, (c).vz, 1)                                                                                                    \
    X(9, (c).mass, 1)                                                                                                  \
    X(10, (c).fx, 1)                                                                                                   \
    X(11, (c).fy, 1)                                                                                                   \
    X(12, (c).fz, 1)                                                                                                   \
    X(13, (c).charge, 1)                                                                                               \
    X(14, (c).type, 1)                                                                                                 \
    X(15, (c).tag, 1)                                                                                                  \
    X(16, (c).image, 3)                                                                                                \
    X(17, (c).num_bond, 1)                                                                                             \
    X(18, (c).bond_atom, (c).MB)                                                                                       \
    X(19, (c).bond_type, (c).MB)                                                                                       \
    X(20, (c).num_angle, 1)                                                                                            \
    X(21, (c).angle_atom, 2 * (c).MA)                                                                                  \
    X(22, (c).angle_type, (c).MA)                                                                                      \
    X(23, (c).num_dihedral, 1)                                                                                         \
    X(24, (c).dihedral_atom, 3 * (c).MD)                                                                               \
    X(25, (c).dihedral_type, (c).MD)                                                                                   \
    X(26, (c).nspecial, 3)                                                                                             \
    X(27, (c).special, (c).MS)
constexpr int kMigColumns = 28;

// Byte offset of each column segment in a migration blob of `rows` rows.
struct MigLayout
{
    int rows = 0;
    std::size_t offset[kMigColumns] = {};
    std::size_t bytes = 0;
};

MigLayout migration_layout(const MigCols& c, int rows)
{
    MigLayout layout;
    layout.rows = rows;
    std::size_t at = kHeaderBytes;
    auto add = [&](int column, const auto* p, int width) {
        layout.offset[column] = at;
        if (p != nullptr && width > 0)
            at += align_segment(static_cast<std::size_t>(rows) * width * sizeof(*p));
    };
#define ATV_MIG_ADD(i, p, w) add(i, p, w);
    ATV_MIG_COLUMNS(ATV_MIG_ADD, c)
#undef ATV_MIG_ADD
    layout.bytes = at;
    return layout;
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

// CUB temp bytes of every per-slot collective MultiGpu issues over
// `capacity` rows (one shared scratch per slot: they run in stream order).
std::size_t collective_bytes(int capacity)
{
    const thrust::counting_iterator<int> rows(0);
    std::size_t need = 0;
    std::size_t bytes = 0;
    CKM(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr), capacity,
                              NearFace{}));
    need = std::max(need, bytes);
    CKM(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr), capacity,
                              OwnerIs{}));
    need = std::max(need, bytes);
    CKM(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr), capacity,
                              HoleOf{}));
    need = std::max(need, bytes);
    CKM(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr), capacity,
                              FillerOf{}));
    need = std::max(need, bytes);
    CKM(cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<std::int64_t*>(nullptr),
                                        static_cast<std::int64_t*>(nullptr), static_cast<int*>(nullptr),
                                        static_cast<int*>(nullptr), capacity));
    need = std::max(need, bytes);
    return std::max<std::size_t>(need, 1);
}

} // namespace

MultiGpu::MultiGpu(int n_gpus) : dm_(n_gpus) {}

MultiGpu::~MultiGpu() { destroy_frames(); }

void MultiGpu::synchronize() const
{
    for (int s = 0; s < count(); ++s)
    {
        dm_.set_device(s);
        CKM(cudaStreamSynchronize(stream_(s)));
    }
}

void MultiGpu::read_counts_(int slot, int out[2]) const
{
    dm_.set_device(slot);
    CKM(cudaStreamSynchronize(stream_(slot)));
    CKM(cudaMemcpy(out, counts_[slot], 2 * sizeof(int), cudaMemcpyDeviceToHost));
}

int MultiGpu::n_local(int slot) const
{
    int c[2];
    read_counts_(slot, c);
    return c[0];
}
int MultiGpu::n_ghost(int slot) const
{
    int c[2];
    read_counts_(slot, c);
    return c[1] - c[0];
}

void MultiGpu::live_host_counts_(int slot)
{
    int c[2];
    read_counts_(slot, c);
    auto& F = frames_[slot];
    F.n_local_ = c[0];
    F.n_ghost_ = c[1] - c[0];
    F.n_atoms_ = c[1];
    auto tuples = [](const int* device_count) {
        int n = 0;
        if (device_count != nullptr)
            CKM(cudaMemcpy(&n, device_count, sizeof(int), cudaMemcpyDeviceToHost));
        return n;
    };
    F.n_bonds_ = tuples(F.bonds.n_bonds);
    F.n_angles_ = tuples(F.angles.n_angles);
    F.n_dihedrals_ = tuples(F.dihedrals.n_dihedrals);
}

void MultiGpu::bound_host_counts_(int slot)
{
    auto& F = frames_[slot];
    // One GPU: no ghosts and no migration, the owned count never changes and
    // the host counts stay exact. More: every row-ranged launch covers the
    // reserve and stops at the device words.
    if (count() > 1)
    {
        F.n_local_ = F.capacity_;
        F.n_ghost_ = 0;
        F.n_atoms_ = F.capacity_;
    }
    else
    {
        int c[2];
        read_counts_(slot, c);
        F.n_local_ = c[0];
        F.n_ghost_ = 0;
        F.n_atoms_ = c[0];
    }
    // Bonded launches cover the tuple reserve and stop at the device count.
    const auto cap = static_cast<std::size_t>(F.capacity_);
    F.n_bonds_ = F.bonds.n_bonds ? static_cast<int>(cap * F.atoms.bond_per_atom) : 0;
    F.n_angles_ = F.angles.n_angles ? static_cast<int>(cap * F.atoms.angle_per_atom) : 0;
    F.n_dihedrals_ = F.dihedrals.n_dihedrals ? static_cast<int>(cap * F.atoms.dihedral_per_atom) : 0;
}

void MultiGpu::destroy_frames()
{
    // Teardown: every device idle before its buffers go.
    for (int s = 0; s < static_cast<int>(frames_.size()); ++s)
    {
        dm_.set_device(s);
        cudaDeviceSynchronize();
    }
    destroy_force_engine(); // frees per-subdomain NeighborList buffers
    destroy_halo_plan();
    destroy_bonded_maps();
    for (int s = 0; s < static_cast<int>(frames_.size()); ++s)
    {
        dm_.set_device(s);
        cudaFree(counts_[s]);
        cudaFree(owner_[s]);
        cudaFree(mig_idx_[s]);
        cudaFree(mig_sel_[s]);
        cudaFree(holes_[s]);
        cudaFree(scratch_[s]);
        for (int d = 0; d < static_cast<int>(channel_[s].size()); ++d)
        {
            auto& ch = channel_[s][d];
            dm_.set_device(s);
            cudaFree(ch.send);
            if (ch.copied)
                cudaEventDestroy(ch.copied);
            dm_.set_device(d);
            cudaFree(ch.recv);
            cudaFree(ch.landed);
            if (ch.free)
                cudaEventDestroy(ch.free);
        }
        dm_.set_device(s);
        cuda::destroy(frames_[s]);
    }
    frames_.clear();
    counts_.clear();
    owner_.clear();
    mig_idx_.clear();
    mig_sel_.clear();
    holes_.clear();
    scratch_.clear();
    scratch_bytes_.clear();
    channel_.clear();
    sort_buf_.clear();
    bonded_ = false;
    halo_cutoff_ = -1.0;
}

namespace
{
/// Copy the topology columns of `rows` of `global`, in that order, to the
/// first rows of `sub`, which has room for the same tuples per atom.
void copy_topology(cpu::Frame& sub, const cpu::Frame& global, const std::vector<int>& rows)
{
    const int MB = static_cast<int>(global.meta.get(kBondPerAtom));
    const int MA = static_cast<int>(global.meta.get(kAnglePerAtom));
    const int MD = static_cast<int>(global.meta.get(kDihedralPerAtom));
    const int MS = static_cast<int>(global.meta.get(kMaxSpecial));
    const auto gnum_bond = global.span(kAtom_num_bond);
    const auto gbond_atom = global.span(kAtom_bond_atom);
    const auto gbond_type = global.span(kAtom_bond_type);
    const auto gnum_angle = global.span(kAtom_num_angle);
    const auto gangle_atom = global.span(kAtom_angle_atom);
    const auto gangle_type = global.span(kAtom_angle_type);
    const auto gnum_dih = global.span(kAtom_num_dihedral);
    const auto gdih_atom = global.span(kAtom_dihedral_atom);
    const auto gdih_type = global.span(kAtom_dihedral_type);
    const auto gnspecial = global.span(kAtom_nspecial);
    const auto gspecial = global.span(kAtom_special);
    auto snum_bond = sub.span(kAtom_num_bond);
    auto sbond_atom = sub.span(kAtom_bond_atom);
    auto sbond_type = sub.span(kAtom_bond_type);
    auto snum_angle = sub.span(kAtom_num_angle);
    auto sangle_atom = sub.span(kAtom_angle_atom);
    auto sangle_type = sub.span(kAtom_angle_type);
    auto snum_dih = sub.span(kAtom_num_dihedral);
    auto sdih_atom = sub.span(kAtom_dihedral_atom);
    auto sdih_type = sub.span(kAtom_dihedral_type);
    auto snspecial = sub.span(kAtom_nspecial);
    auto sspecial = sub.span(kAtom_special);
    for (int k = 0; k < static_cast<int>(rows.size()); ++k)
    {
        const int g = rows[k];
        snum_bond[k] = gnum_bond[g];
        for (int m = 0; m < MB; ++m)
        {
            sbond_atom[k * MB + m] = gbond_atom[g * MB + m];
            sbond_type[k * MB + m] = gbond_type[g * MB + m];
        }
        snum_angle[k] = gnum_angle[g];
        for (int m = 0; m < MA; ++m)
        {
            sangle_atom[k * 2 * MA + 2 * m] = gangle_atom[g * 2 * MA + 2 * m];
            sangle_atom[k * 2 * MA + 2 * m + 1] = gangle_atom[g * 2 * MA + 2 * m + 1];
            sangle_type[k * MA + m] = gangle_type[g * MA + m];
        }
        snum_dih[k] = gnum_dih[g];
        for (int m = 0; m < MD; ++m)
        {
            sdih_atom[k * 3 * MD + 3 * m] = gdih_atom[g * 3 * MD + 3 * m];
            sdih_atom[k * 3 * MD + 3 * m + 1] = gdih_atom[g * 3 * MD + 3 * m + 1];
            sdih_atom[k * 3 * MD + 3 * m + 2] = gdih_atom[g * 3 * MD + 3 * m + 2];
            sdih_type[k * MD + m] = gdih_type[g * MD + m];
        }
        for (int t = 0; t < 3; ++t)
            snspecial[k * 3 + t] = gnspecial[g * 3 + t];
        for (int t = 0; t < MS; ++t)
            sspecial[k * MS + t] = gspecial[g * MS + t];
    }
}
} // namespace

void MultiGpu::partition(const cpu::Frame& global, double ghost_headroom, double migrate_headroom)
{
    cpu::md::internal::require_masses(global, 0, "MultiGpu::partition");
    destroy_frames();
    if (!(ghost_headroom >= 0.0) || !(migrate_headroom >= 0.0))
        throw std::invalid_argument("MultiGpu::partition: headrooms must be non-negative");
    const int N = dm_.count();
    const int ng = global.nlocal();
    n_global_ = ng;
    ghost_headroom_ = ghost_headroom;

    // Global orthorhombic box edge lengths.
    const Mat3& gcell = global.box.cell();
    const double Lx = gcell(0, 0);
    const double Ly = gcell(1, 1);
    const double Lz = gcell(2, 2);
    box_L_[0] = Lx;
    box_L_[1] = Ly;
    box_L_[2] = Lz;
    grid_ = std::make_unique<SpatialGrid>(N, Lx, Ly, Lz);

    // Global per-atom columns (host spans; blocks+meta+box frame).
    const auto gx = global.span(kAtom_x);
    const auto gy = global.span(kAtom_y);
    const auto gz = global.span(kAtom_z);
    const auto gvx = global.span(kAtom_vx);
    const auto gvy = global.span(kAtom_vy);
    const auto gvz = global.span(kAtom_vz);
    const auto gmass = global.span(kAtom_mass);
    const auto gcharge = global.span(kAtom_charge);
    const auto gtype = global.span(kAtom_type);
    const auto gtag = global.span(kAtom_tag);

    // Bucket global atom indices by owner slab.
    std::vector<std::vector<int>> buckets(N);
    for (int i = 0; i < ng; ++i)
    {
        int owner = grid_->owner_of(gx[i], gy[i], gz[i]);
        buckets[owner].push_back(i);
    }

    // Detect bonded topology once: only then is per-atom bonded SoA carried
    // to each subdomain (a pure-LJ system keeps the device SoA null).
    bool has_bonded = false;
    int MB = 0;
    int MA = 0;
    int MD = 0;
    int MS = 0;
    if (global.has_bonded())
    {
        if (global.meta.get(kImproperPerAtom) > 0)
        {
            const auto count = global.span(kAtom_num_improper);
            for (int i = 0; i < ng; ++i)
            {
                if (count[i] != 0)
                {
                    throw std::runtime_error("MultiGpu::partition: improper topology requires "
                                             "single-GPU transfer");
                }
            }
        }
        MB = static_cast<int>(global.meta.get(kBondPerAtom));
        MA = static_cast<int>(global.meta.get(kAnglePerAtom));
        MD = static_cast<int>(global.meta.get(kDihedralPerAtom));
        MS = static_cast<int>(global.meta.get(kMaxSpecial));
        const auto gnb = global.span(kAtom_num_bond);
        const auto gna = global.span(kAtom_num_angle);
        const auto gnd = global.span(kAtom_num_dihedral);
        for (int i = 0; i < ng; ++i)
        {
            if (gnb[i] || gna[i] || gnd[i])
            {
                has_bonded = true;
                break;
            }
        }
    }

    frames_.resize(N);
    counts_.assign(N, nullptr);
    owner_.assign(N, nullptr);
    mig_idx_.assign(N, nullptr);
    mig_sel_.assign(N, nullptr);
    holes_.assign(N, nullptr);
    scratch_.assign(N, nullptr);
    scratch_bytes_.assign(N, 0);
    channel_.assign(N, std::vector<MigrationChannel>(N > 1 ? N : 0));
    int max_owned = 0;
    for (int s = 0; s < N; ++s)
    {
        const auto& idx = buckets[s];
        const int cnt = static_cast<int>(idx.size());
        max_owned = std::max(max_owned, cnt);

        // Build the subdomain CPU frame (owned atoms only). The box stays the
        // GLOBAL cell — positions are global coordinates and PBC is global, so
        // each subdomain's neighbor list min-images against the full box.
        cpu::Frame sub(cnt > 0 ? cnt : 1);
        sub.set_nlocal(cnt);
        sub.box = global.box;
        // The subdomain SoA (halo, migration) carries the force-field type
        // and not the species: no multi-GPU force term reads Z, and results
        // return to the global frame by tag (gather / gather_forces), whose
        // own species column is untouched.
        sub.block("atoms").erase(kAtom_atomic_number.key);
        auto sx = sub.span(kAtom_x);
        auto sy = sub.span(kAtom_y);
        auto sz = sub.span(kAtom_z);
        auto svx = sub.span(kAtom_vx);
        auto svy = sub.span(kAtom_vy);
        auto svz = sub.span(kAtom_vz);
        auto smass = sub.span(kAtom_mass);
        auto scharge = sub.span(kAtom_charge);
        auto stype = sub.span(kAtom_type);
        auto stag = sub.span(kAtom_tag);
        for (int k = 0; k < cnt; ++k)
        {
            const int g = idx[k];
            sx[k] = gx[g];
            sy[k] = gy[g];
            sz[k] = gz[g];
            svx[k] = gvx[g];
            svy[k] = gvy[g];
            svz[k] = gvz[g];
            smass[k] = gmass[g];
            scharge[k] = gcharge[g];
            stype[k] = gtype[g];
            stag[k] = gtag[g];
        }

        // Materialize on this slot's GPU with headroom so ghosts and
        // migrants land in [n_local, capacity) without reallocation. Floor of
        // +64 covers tiny subdomains where cnt*headroom rounds to ~0.
        const int extra = std::max(64, static_cast<int>(cnt * ghost_headroom));
        dm_.set_device(s);
        frames_[s] = cpu::to_cuda(sub, cnt + extra);
        // Upload owner-filtered topology as tags. Cross-partition partners
        // obtain local rows only once the halo is available.
        if (has_bonded)
        {
            sub.reserve_topology(MB, MA, MD, MS);
            copy_topology(sub, global, idx);
            cuda::materialize_per_atom_bonded(frames_[s], sub);
        }

        // Device count words; the frame's row-ranged kernels stop at them.
        auto& F = frames_[s];
        CKM(ATV::cuda::device_malloc(&counts_[s], kCountWords * sizeof(int)));
        const int words[kCountWords] = {cnt, cnt, 0, 0, 0, cnt, 0, 0};
        CKM(cudaMemcpy(counts_[s], words, sizeof(words), cudaMemcpyHostToDevice));
        F.row_counts = counts_[s];
        scratch_bytes_[s] = collective_bytes(F.capacity_);
        CKM(ATV::cuda::device_malloc(&scratch_[s], scratch_bytes_[s]));
        if (N > 1)
        {
            const auto cap = static_cast<std::size_t>(F.capacity_);
            CKM(ATV::cuda::device_malloc(&owner_[s], cap * sizeof(int)));
            CKM(ATV::cuda::device_malloc(&mig_idx_[s], cap * sizeof(int)));
            CKM(ATV::cuda::device_malloc(&mig_sel_[s], N * sizeof(int)));
            CKM(ATV::cuda::device_malloc(&holes_[s], (2 * cap + 2) * sizeof(int)));
        }
    }
    bonded_ = has_bonded;

    // Migration channels: each carries a fixed reserve of rows.
    if (N > 1)
    {
        int min_capacity = frames_[0].capacity_;
        for (int s = 1; s < N; ++s)
            min_capacity = std::min(min_capacity, frames_[s].capacity_);
        migrate_rows_ = std::min(min_capacity, std::max(64, static_cast<int>(std::ceil(max_owned * migrate_headroom))));
        const MigLayout layout = migration_layout(columns_of(frames_[0]), migrate_rows_);
        for (int src = 0; src < N; ++src)
        {
            for (int dst = 0; dst < N; ++dst)
            {
                if (dst == src)
                    continue;
                auto& ch = channel_[src][dst];
                dm_.set_device(src);
                CKM(ATV::cuda::device_malloc(&ch.send, layout.bytes));
                CKM(cudaEventCreateWithFlags(&ch.copied, cudaEventDisableTiming));
                dm_.set_device(dst);
                CKM(ATV::cuda::device_malloc(&ch.recv, layout.bytes));
                CKM(ATV::cuda::device_malloc(&ch.landed, 2 * sizeof(int)));
                CKM(cudaEventCreateWithFlags(&ch.free, cudaEventDisableTiming));
            }
        }
    }
    // Bonded tag maps over every reserved row.
    if (bonded_)
    {
        tagmap_key_.assign(N, nullptr);
        tagmap_tag_.assign(N, nullptr);
        tagmap_iota_.assign(N, nullptr);
        tagmap_idx_.assign(N, nullptr);
        for (int s = 0; s < N; ++s)
        {
            dm_.set_device(s);
            const auto cap = static_cast<std::size_t>(frames_[s].capacity_);
            CKM(ATV::cuda::device_malloc(&tagmap_key_[s], cap * sizeof(std::int64_t)));
            CKM(ATV::cuda::device_malloc(&tagmap_tag_[s], cap * sizeof(std::int64_t)));
            CKM(ATV::cuda::device_malloc(&tagmap_iota_[s], cap * sizeof(int)));
            CKM(ATV::cuda::device_malloc(&tagmap_idx_[s], cap * sizeof(int)));
        }
    }
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        CKM(cudaDeviceSynchronize());
        bound_host_counts_(s);
    }
}

// ── Halo ────────────────────────────────────────────────────────────────────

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
        CKM(ATV::cuda::device_malloc(&p.idx, frames_[p.src].capacity_ * sizeof(int)));
        CKM(ATV::cuda::device_malloc(&p.selected, sizeof(int)));
        CKM(cudaMemset(p.selected, 0, sizeof(int)));
        CKM(ATV::cuda::device_malloc(&p.blob_src, L.bytes));
        CKM(cudaEventCreateWithFlags(&p.forward_copied, cudaEventDisableTiming));
        CKM(cudaEventCreateWithFlags(&p.src_free, cudaEventDisableTiming));
        dm_.set_device(p.dst);
        CKM(ATV::cuda::device_malloc(&p.landed, 2 * sizeof(int)));
        CKM(cudaMemset(p.landed, 0, 2 * sizeof(int)));
        CKM(ATV::cuda::device_malloc(&p.blob_dst, L.bytes));
        CKM(cudaEventCreateWithFlags(&p.reverse_copied, cudaEventDisableTiming));
        CKM(cudaEventCreateWithFlags(&p.dst_free, cudaEventDisableTiming));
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
        CKM(cudaGetLastError());
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        // The sendable set of every subdomain: owned + prior-axis ghosts.
        for (int s = 0; s < N; ++s)
        {
            dm_.set_device(s);
            snapshot_send_k<<<1, 1, 0, stream_(s)>>>(counts_[s], axis);
            CKM(cudaGetLastError());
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
            CKM(cub::DeviceSelect::If(scratch_[p.src], bytes, thrust::counting_iterator<int>(0), p.idx, p.selected,
                                      sf.capacity_, near, ss));
            halo_pack_build_k<<<blocks_for(L.rows), kBlock, 0, ss>>>(p.blob_src, L.x, L.y, L.z, L.tag, L.type, p.idx,
                                                                     p.selected, L.rows, a.x, a.y, a.z, a.tag, a.type,
                                                                     sf.force_fault);
            CKM(cudaGetLastError());
            CKM(cudaStreamWaitEvent(ss, p.dst_free, 0));
            CKM(cudaMemcpyPeerAsync(p.blob_dst, dm_.device_id(p.dst), p.blob_src, dm_.device_id(p.src), L.build_bytes,
                                    ss));
            CKM(cudaEventRecord(p.forward_copied, ss));
            CKM(cudaEventRecord(p.src_free, ss));
            dm_.set_device(p.dst);
            CKM(cudaStreamWaitEvent(ds, p.forward_copied, 0));
            halo_land_k<<<1, 1, 0, ds>>>(counts_[p.dst], p.landed, p.blob_dst, df.capacity_, df.force_fault);
            const auto& da = df.atoms;
            halo_unpack_build_k<<<blocks_for(L.rows), kBlock, 0, ds>>>(p.blob_dst, L.x, L.y, L.z, L.tag, L.type,
                                                                       p.landed, da.x, da.y, da.z, da.tag, da.type);
            CKM(cudaGetLastError());
            CKM(cudaEventRecord(p.dst_free, ds));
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
            CKM(cudaMemcpy(&moved, p.selected, sizeof(int), cudaMemcpyDeviceToHost));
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
            CKM(cudaGetLastError());
            CKM(cudaStreamWaitEvent(ss, p.dst_free, 0));
            CKM(cudaMemcpyPeerAsync(p.blob_dst, dm_.device_id(p.dst), p.blob_src, dm_.device_id(p.src), L.forward_bytes,
                                    ss));
            CKM(cudaEventRecord(p.forward_copied, ss));
            CKM(cudaEventRecord(p.src_free, ss));
            dm_.set_device(p.dst);
            CKM(cudaStreamWaitEvent(ds, p.forward_copied, 0));
            const auto& da = frames_[p.dst].atoms;
            halo_unpack_positions_k<<<blocks_for(L.rows), kBlock, 0, ds>>>(p.blob_dst, L.x, L.y, L.z, p.landed, da.x,
                                                                           da.y, da.z);
            CKM(cudaGetLastError());
            CKM(cudaEventRecord(p.dst_free, ds));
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
            CKM(cudaGetLastError());
            CKM(cudaStreamWaitEvent(ds, p.src_free, 0));
            CKM(cudaMemcpyPeerAsync(p.blob_src, dm_.device_id(p.src), p.blob_dst, dm_.device_id(p.dst), L.reverse_bytes,
                                    ds));
            CKM(cudaEventRecord(p.reverse_copied, ds));
            CKM(cudaEventRecord(p.dst_free, ds));
            dm_.set_device(p.src);
            CKM(cudaStreamWaitEvent(ss, p.reverse_copied, 0));
            auto& sf = frames_[p.src];
            halo_add_forces_k<<<blocks_for(L.rows), kBlock, 0, ss>>>(p.blob_src, L.fx, L.fy, L.fz, p.idx, p.selected,
                                                                     L.rows, sf.atoms.fx, sf.atoms.fy, sf.atoms.fz,
                                                                     sf.force_fault);
            CKM(cudaGetLastError());
            CKM(cudaEventRecord(p.src_free, ss));
        }
    }
}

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
        CKM(cudaGetLastError());
    }
}

void MultiGpu::run_nve(BigInt steps, double dt, double cutoff, double epsilon, double sigma)
{
    build_halo(cutoff);
    compute_lj_bruteforce(cutoff, epsilon, sigma);
    const auto dtr = static_cast<mixed_t>(dt);
    const auto ftm2v = static_cast<mixed_t>(units_.velocity_impulse.scale());
    const auto t0 = std::chrono::steady_clock::now();
    {
        const nvtx::Range range(run_message(false), ProfileCategory::other);
        for (BigInt step = 0; step < steps; ++step)
        {
            for (int s = 0; s < count(); ++s)
            {
                auto& F = frames_[s];
                dm_.set_device(s);
                auto& a = F.atoms;
                vv_first<<<blocks_for(F.n_local_), kBlock, 0, stream_(s)>>>(
                    a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr, a.vx, a.vy, a.vz, a.fx, a.fy, a.fz, a.mass,
                    F.force_fault, a.tag, step, counts_[s], F.n_local_, dtr, ftm2v);
                CKM(cudaGetLastError());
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
                CKM(cudaGetLastError());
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

// ── Cross-GPU bonded topology ───────────────────────────────────────────────

void MultiGpu::rebuild_bonded_tuples()
{
    if (!bonded_)
        return;
    const int N = count();
    for (int s = 0; s < N; ++s)
    {
        auto& F = frames_[s];
        auto& a = F.atoms;
        const int cap = F.capacity_;
        auto* const st = stream_(s);
        dm_.set_device(s);
        // The sorted (tag → row) map over every reserved row.
        tag_keys_k<<<blocks_for(cap), kBlock, 0, st>>>(a.tag, counts_[s], cap, tagmap_key_[s], tagmap_iota_[s]);
        CKM(cudaGetLastError());
        std::size_t bytes = scratch_bytes_[s];
        CKM(cub::DeviceRadixSort::SortPairs(scratch_[s], bytes, tagmap_key_[s], tagmap_tag_[s], tagmap_iota_[s],
                                            tagmap_idx_[s], cap, 0, static_cast<int>(sizeof(std::int64_t) * 8), st));
        const std::int64_t* tags = tagmap_tag_[s];
        const int* rows = tagmap_idx_[s];
        // Each tuple type with a positive stride has reserved flat arrays and
        // a device count, the append counter of its kernel.
        if (F.bonds.n_bonds)
        {
            CKM(cudaMemsetAsync(F.bonds.n_bonds, 0, sizeof(int), st));
            rematerialize_bonds_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_bond, a.bond_atom, a.bond_type, a.bond_per_atom, counts_[s], cap, tags, rows, F.bonds.atomi,
                F.bonds.atomj, F.bonds.type, F.bonds.n_bonds, F.force_fault);
            CKM(cudaGetLastError());
        }
        if (F.angles.n_angles)
        {
            CKM(cudaMemsetAsync(F.angles.n_angles, 0, sizeof(int), st));
            rematerialize_angles_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_angle, a.angle_atom, a.angle_type, a.angle_per_atom, counts_[s], cap, tags, rows, F.angles.atomi,
                F.angles.atomj, F.angles.atomk, F.angles.type, F.angles.n_angles, F.force_fault);
            CKM(cudaGetLastError());
        }
        if (F.dihedrals.n_dihedrals)
        {
            CKM(cudaMemsetAsync(F.dihedrals.n_dihedrals, 0, sizeof(int), st));
            rematerialize_dihedrals_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_dihedral, a.dihedral_atom, a.dihedral_type, a.dihedral_per_atom, counts_[s], cap, tags, rows,
                F.dihedrals.atomi, F.dihedrals.atomj, F.dihedrals.atomk, F.dihedrals.atoml, F.dihedrals.type,
                F.dihedrals.n_dihedrals, F.force_fault);
            CKM(cudaGetLastError());
        }
        // Special-bonds exclusions of the owned rows, partners resolved to
        // owned OR ghost rows, baked by the next neighbor rebuild.
        if (special_bonds_)
        {
            special_exclusions_k<<<blocks_for(cap), kBlock, 0, st>>>(a.nspecial, a.special, a.maxspecial, counts_[s],
                                                                     cap, tags, rows, excl_partners_[s], excl_fill_[s]);
            ghost_exclusions_k<<<blocks_for(cap), kBlock, 0, st>>>(a.maxspecial, counts_[s], cap, excl_partners_[s],
                                                                   excl_fill_[s], F.force_fault);
            CKM(cudaGetLastError());
        }
    }
}

void MultiGpu::destroy_bonded_maps()
{
    for (std::size_t s = 0; s < tagmap_tag_.size(); ++s)
    {
        dm_.set_device(static_cast<int>(s));
        cudaFree(tagmap_key_[s]);
        cudaFree(tagmap_tag_[s]);
        cudaFree(tagmap_iota_[s]);
        cudaFree(tagmap_idx_[s]);
    }
    tagmap_key_.clear();
    tagmap_tag_.clear();
    tagmap_iota_.clear();
    tagmap_idx_.clear();
}

void MultiGpu::setup_bonded(std::vector<double> bond_K, std::vector<double> bond_r0, std::vector<double> angle_K,
                            std::vector<double> angle_theta0, std::vector<std::array<double, 5>> dihedral_C,
                            const BondFactory& bond_factory, const AngleFactory& angle_factory,
                            const DihedralFactory& dihedral_factory)
{
    if (!engine_ready_)
        throw std::runtime_error("MultiGpu::setup_bonded: call setup_force_engine first");
    const int N = count();
    bond_.resize(N);
    angle_.resize(N);
    dihedral_.resize(N);
    const bool do_angle = !angle_K.empty();
    const bool do_dih = !dihedral_C.empty();
    auto default_bond = [&bond_K, &bond_r0]() -> std::unique_ptr<cuda::Bond> {
        return std::make_unique<cuda::BondHarmonic>(bond_K, bond_r0);
    };
    auto default_angle = [&angle_K, &angle_theta0]() -> std::unique_ptr<cuda::Angle> {
        return std::make_unique<cuda::AngleHarmonic>(angle_K, angle_theta0);
    };
    auto default_dih = [&dihedral_C]() -> std::unique_ptr<cuda::Dihedral> {
        return std::make_unique<cuda::DihedralMultiHarmonic>(dihedral_C);
    };
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        // Build-time checks read the live tuples (none before the first
        // rebuild); launches then cover the reserve.
        live_host_counts_(s);
        cuda::BuildContext bc{ctx_[s], frames_[s]};
        bond_[s] = bond_factory ? bond_factory() : default_bond();
        bond_[s]->build(bc);
        if (do_angle)
        {
            angle_[s] = angle_factory ? angle_factory() : default_angle();
            angle_[s]->build(bc);
        }
        if (do_dih)
        {
            dihedral_[s] = dihedral_factory ? dihedral_factory() : default_dih();
            dihedral_[s]->build(bc);
        }
        bound_host_counts_(s);
    }
}

void MultiGpu::compute_bonded_forces()
{
    const int N = count();
    if (static_cast<int>(bond_.size()) != N)
        throw std::runtime_error("MultiGpu::compute_bonded_forces: call setup_bonded first");
    for (int s = 0; s < N; ++s)
    {
        auto& F = frames_[s];
        dm_.set_device(s);
        auto* const st = stream_(s);
        const auto rows = static_cast<std::size_t>(F.n_atoms_);
        CKM(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.scalars, 0, sizeof(SystemScalars), st));
        cuda::LaunchContext lc{ctx_[s], F};
        bond_[s]->launch(lc);
        if (angle_[s])
            angle_[s]->launch(lc);
        if (dihedral_[s])
            dihedral_[s]->launch(lc);
    }
    reverse_comm(); // ghost-row deposits onto their owners
    acc_t energy = 0;
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        CKM(cudaStreamSynchronize(stream_(s)));
        cuda::throw_if_force_fault(frames_[s]);
        SystemScalars sc{};
        CKM(cudaMemcpy(&sc, frames_[s].scalars, sizeof(SystemScalars), cudaMemcpyDeviceToHost));
        energy += static_cast<acc_t>(sc.energy);
    }
    bonded_energy_ = energy;
}

void MultiGpu::enable_special_bonds()
{
    const int N = count();
    if (static_cast<int>(pair_.size()) != N)
        throw std::runtime_error("MultiGpu::enable_special_bonds: call setup_force_engine first");
    if (!bonded_)
    {
        throw std::invalid_argument("MultiGpu::enable_special_bonds: the frame has no bonded "
                                    "topology");
    }
    for (int s = 0; s < N; ++s)
    {
        if (frames_[s].atoms.maxspecial <= 0)
        {
            throw std::invalid_argument("MultiGpu::enable_special_bonds: the frame carries no special "
                                        "list; build it first (cpu::Frame::build_special_list)");
        }
    }
    excl_offsets_.assign(N, nullptr);
    excl_partners_.assign(N, nullptr);
    excl_fill_.assign(N, nullptr);
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        const int cap = frames_[s].capacity_;
        const int MS = frames_[s].atoms.maxspecial;
        CKM(ATV::cuda::device_malloc(&excl_offsets_[s], (cap + 1) * sizeof(int)));
        CKM(ATV::cuda::device_malloc(&excl_partners_[s], static_cast<std::size_t>(cap) * MS * sizeof(int)));
        CKM(ATV::cuda::device_malloc(&excl_fill_[s], cap * sizeof(int)));
        CKM(cudaMemset(excl_partners_[s], 0xff, static_cast<std::size_t>(cap) * MS * sizeof(int)));
        stride_offsets_k<<<blocks_for(cap + 1), kBlock>>>(excl_offsets_[s], cap, MS);
        CKM(cudaGetLastError());
        pair_[s]->enable_full_exclusions(); // full 1-2/1-3/1-4 exclusion
    }
    special_bonds_ = true;
    build_pairs_(); // rebuild with exclusions; publish the device lists
    synchronize();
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
        CKM(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.scalars, 0, sizeof(SystemScalars), st));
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
            CKM(cudaStreamSynchronize(stream_(s)));
            cuda::throw_if_force_fault(frames_[s]);
            SystemScalars sc{};
            CKM(cudaMemcpy(&sc, frames_[s].scalars, sizeof(SystemScalars), cudaMemcpyDeviceToHost));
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
        CKM(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        CKM(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        cuda::LaunchContext lc{ctx_[s], F};
        nlist_[s]->launch(lc); // republish the pair list
        pair_[s]->launch(lc);
    }
}

void MultiGpu::run_nve_nlist(BigInt steps, double dt, double cutoff, double epsilon, double sigma,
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
        for (BigInt step = 0; step < steps; ++step)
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
                    CKM(cudaGetLastError());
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
                    CKM(cudaGetLastError());
                }
            });
        }
    }
    retrieve_run_(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), steps);
}

void MultiGpu::run_nve_pe(BigInt steps, double dt, int reneigh_every)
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
        for (BigInt step = 0; step < steps; ++step)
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
                    CKM(cudaGetLastError());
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
                    CKM(cudaGetLastError());
                }
            });
        }
    }
    retrieve_run_(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), steps);
}

// ── Migration: atoms crossing subdomain boundaries change owner GPU ────────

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
        CKM(cudaGetLastError());
        CKM(cudaMemsetAsync(mig_sel_[src], 0, N * sizeof(int), st));
        for (int dst = 0; dst < N; ++dst)
        {
            if (dst == src)
                continue;
            auto& ch = channel_[src][dst];
            std::size_t bytes = scratch_bytes_[src];
            CKM(cub::DeviceSelect::If(scratch_[src], bytes, rows, mig_idx_[src], mig_sel_[src] + dst, cap,
                                      OwnerIs{owner_[src], dst}, st));
            mig_pack_k<<<blocks_for(layout.rows), kBlock, 0, st>>>(cols, layout, ch.send, mig_idx_[src],
                                                                   mig_sel_[src] + dst, F.force_fault);
            CKM(cudaGetLastError());
            CKM(cudaStreamWaitEvent(st, ch.free, 0));
            CKM(cudaMemcpyPeerAsync(ch.recv, dm_.device_id(dst), ch.send, dm_.device_id(src), layout.bytes, st));
            CKM(cudaEventRecord(ch.copied, st));
        }
        mig_keep_k<<<1, 1, 0, st>>>(counts_[src], mig_sel_[src], N, src);
        CKM(cudaGetLastError());
        int* holes = holes_[src];
        int* fillers = holes + cap;
        int* hole_counts = holes + 2 * static_cast<std::size_t>(cap);
        std::size_t bytes = scratch_bytes_[src];
        CKM(cub::DeviceSelect::If(scratch_[src], bytes, rows, holes, hole_counts, cap,
                                  HoleOf{owner_[src], counts_[src], src}, st));
        bytes = scratch_bytes_[src];
        CKM(cub::DeviceSelect::If(scratch_[src], bytes, rows, fillers, hole_counts + 1, cap,
                                  FillerOf{owner_[src], counts_[src], src}, st));
        // Holes never outnumber the leavers a channel set can carry unless a
        // channel overflowed (a fault that freezes the run).
        mig_fill_holes_k<<<blocks_for(static_cast<long long>(N - 1) * migrate_rows_), kBlock, 0, st>>>(
            cols, holes, fillers, hole_counts);
        mig_compact_k<<<1, 1, 0, st>>>(counts_[src]);
        CKM(cudaGetLastError());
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
            CKM(cudaStreamWaitEvent(st, ch.copied, 0));
            mig_land_k<<<1, 1, 0, st>>>(counts_[dst], ch.landed, ch.recv, F.capacity_, F.force_fault);
            mig_unpack_k<<<blocks_for(layout.rows), kBlock, 0, st>>>(cols, layout, ch.recv, ch.landed);
            CKM(cudaGetLastError());
            CKM(cudaEventRecord(ch.free, st));
        }
    }
}

// ── Gather (outside the run loops: waits) ───────────────────────────────────

void MultiGpu::gather_forces(cpu::Frame& out) const
{
    if (out.nlocal() < n_global_)
        throw std::runtime_error("MultiGpu::gather_forces: out frame too small");
    const int nout = out.nlocal();
    auto ofx = out.span(kAtom_fx);
    auto ofy = out.span(kAtom_fy);
    auto ofz = out.span(kAtom_fz);
    for (int s = 0; s < count(); ++s)
    {
        const int cnt = n_local(s); // waits for the device
        if (cnt == 0)
            continue;
        cpu::Frame tmp(cnt);
        dm_.set_device(s);
        cuda::to_cpu(frames_[s], tmp);
        // Resolve each owned atom's global slot by its persistent TAG.
        const auto ttag = tmp.span(kAtom_tag);
        const auto tfx = tmp.span(kAtom_fx);
        const auto tfy = tmp.span(kAtom_fy);
        const auto tfz = tmp.span(kAtom_fz);
        for (int k = 0; k < cnt; ++k)
        {
            const int g = static_cast<int>(ttag[k]);
            if (g < 0 || g >= nout)
                continue;
            ofx[g] = tfx[k];
            ofy[g] = tfy[k];
            ofz[g] = tfz[k];
        }
    }
}

void MultiGpu::gather(cpu::Frame& out) const
{
    if (out.nlocal() < n_global_)
        throw std::runtime_error("MultiGpu::gather: out frame too small");
    const int nout = out.nlocal();
    auto ox = out.span(kAtom_x);
    auto oy = out.span(kAtom_y);
    auto oz = out.span(kAtom_z);
    auto ovx = out.span(kAtom_vx);
    auto ovy = out.span(kAtom_vy);
    auto ovz = out.span(kAtom_vz);
    for (int s = 0; s < count(); ++s)
    {
        const int cnt = n_local(s); // waits for the device
        if (cnt == 0)
            continue;
        cpu::Frame tmp(cnt);
        dm_.set_device(s);
        cuda::to_cpu(frames_[s], tmp);
        // Scatter owned atoms back to their global slots by persistent TAG.
        const auto ttag = tmp.span(kAtom_tag);
        const auto tx = tmp.span(kAtom_x);
        const auto ty = tmp.span(kAtom_y);
        const auto tz = tmp.span(kAtom_z);
        const auto tvx = tmp.span(kAtom_vx);
        const auto tvy = tmp.span(kAtom_vy);
        const auto tvz = tmp.span(kAtom_vz);
        for (int k = 0; k < cnt; ++k)
        {
            const int g = static_cast<int>(ttag[k]);
            if (g < 0 || g >= nout)
                continue;
            ox[g] = tx[k];
            oy[g] = ty[k];
            oz[g] = tz[k];
            ovx[g] = tvx[k];
            ovy[g] = tvy[k];
            ovz[g] = tvz[k];
        }
    }
}

} // namespace ATV::cuda::md
