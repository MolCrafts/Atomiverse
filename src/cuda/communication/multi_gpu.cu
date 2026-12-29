/// @file cuda/communication/multi_gpu.cu
/// @brief MultiGpu setup: device frames and counts, partition of a global
///        Frame, gather and release. Every count the device decides stays on
///        the device (iron law 10).
///
/// The other members are in multi_gpu_halo.cu, multi_gpu_migration.cu,
/// multi_gpu_bonded.cu and multi_gpu_run.cu.

#include "atom_cell_sort.cuh"
#include "atomiverse/cpu/dynamics/internal/masses.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "internal/multi_gpu_rows.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cuda::md
{
using namespace internal; // multi_gpu_rows.cuh

namespace
{
// CUB temp bytes of every per-slot collective MultiGpu issues over
// `capacity` rows (one shared scratch per slot: they run in stream order).
std::size_t collective_bytes(int capacity)
{
    const thrust::counting_iterator<int> rows(0);
    std::size_t need = 0;
    std::size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                         capacity, NearFace{}));
    need = std::max(need, bytes);
    ATV_CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                         capacity, OwnerIs{}));
    need = std::max(need, bytes);
    ATV_CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                         capacity, HoleOf{}));
    need = std::max(need, bytes);
    ATV_CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, rows, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                         capacity, FillerOf{}));
    need = std::max(need, bytes);
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<std::int64_t*>(nullptr),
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
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream_(s)));
    }
}

void MultiGpu::read_counts_(int slot, int out[2]) const
{
    dm_.set_device(slot);
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_(slot)));
    ATV_CUDA_CHECK(cudaMemcpy(out, counts_[slot], 2 * sizeof(int), cudaMemcpyDeviceToHost));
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
            ATV_CUDA_CHECK(cudaMemcpy(&n, device_count, sizeof(int), cudaMemcpyDeviceToHost));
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
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&counts_[s], kCountWords * sizeof(int)));
        const int words[kCountWords] = {cnt, cnt, 0, 0, 0, cnt, 0, 0};
        ATV_CUDA_CHECK(cudaMemcpy(counts_[s], words, sizeof(words), cudaMemcpyHostToDevice));
        F.row_counts = counts_[s];
        scratch_bytes_[s] = collective_bytes(F.capacity_);
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch_[s], scratch_bytes_[s]));
        if (N > 1)
        {
            const auto cap = static_cast<std::size_t>(F.capacity_);
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&owner_[s], cap * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&mig_idx_[s], cap * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&mig_sel_[s], N * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&holes_[s], (2 * cap + 2) * sizeof(int)));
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
                ATV_CUDA_CHECK(ATV::cuda::device_malloc(&ch.send, layout.bytes));
                ATV_CUDA_CHECK(cudaEventCreateWithFlags(&ch.copied, cudaEventDisableTiming));
                dm_.set_device(dst);
                ATV_CUDA_CHECK(ATV::cuda::device_malloc(&ch.recv, layout.bytes));
                ATV_CUDA_CHECK(ATV::cuda::device_malloc(&ch.landed, 2 * sizeof(int)));
                ATV_CUDA_CHECK(cudaEventCreateWithFlags(&ch.free, cudaEventDisableTiming));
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
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&tagmap_key_[s], cap * sizeof(std::int64_t)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&tagmap_tag_[s], cap * sizeof(std::int64_t)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&tagmap_iota_[s], cap * sizeof(int)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&tagmap_idx_[s], cap * sizeof(int)));
        }
    }
    for (int s = 0; s < N; ++s)
    {
        dm_.set_device(s);
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        bound_host_counts_(s);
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
