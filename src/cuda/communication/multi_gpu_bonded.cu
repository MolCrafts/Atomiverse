/// @file cuda/communication/multi_gpu_bonded.cu
/// @brief MultiGpu topology: the bonded tuples and special-bond exclusions of
///        a subdomain, rebuilt from the global tags its rows carry.

#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
// Concrete force styles built by the default factories (the header carries
// only the abstract bases).
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "internal/multi_gpu_rows.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::md
{
using namespace internal; // multi_gpu_rows.cuh

namespace
{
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

} // namespace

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
        ATV_CUDA_CHECK(cudaGetLastError());
        std::size_t bytes = scratch_bytes_[s];
        ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch_[s], bytes, tagmap_key_[s], tagmap_tag_[s],
                                                       tagmap_iota_[s], tagmap_idx_[s], cap, 0,
                                                       static_cast<int>(sizeof(std::int64_t) * 8), st));
        const std::int64_t* tags = tagmap_tag_[s];
        const int* rows = tagmap_idx_[s];
        // Each tuple type with a positive stride has reserved flat arrays and
        // a device count, the append counter of its kernel.
        if (F.bonds.n_bonds)
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(F.bonds.n_bonds, 0, sizeof(int), st));
            rematerialize_bonds_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_bond, a.bond_atom, a.bond_type, a.bond_per_atom, counts_[s], cap, tags, rows, F.bonds.atomi,
                F.bonds.atomj, F.bonds.type, F.bonds.n_bonds, F.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (F.angles.n_angles)
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(F.angles.n_angles, 0, sizeof(int), st));
            rematerialize_angles_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_angle, a.angle_atom, a.angle_type, a.angle_per_atom, counts_[s], cap, tags, rows, F.angles.atomi,
                F.angles.atomj, F.angles.atomk, F.angles.type, F.angles.n_angles, F.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        if (F.dihedrals.n_dihedrals)
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(F.dihedrals.n_dihedrals, 0, sizeof(int), st));
            rematerialize_dihedrals_k<<<blocks_for(cap), kBlock, 0, st>>>(
                a.num_dihedral, a.dihedral_atom, a.dihedral_type, a.dihedral_per_atom, counts_[s], cap, tags, rows,
                F.dihedrals.atomi, F.dihedrals.atomj, F.dihedrals.atomk, F.dihedrals.atoml, F.dihedrals.type,
                F.dihedrals.n_dihedrals, F.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        // Special-bonds exclusions of the owned rows, partners resolved to
        // owned OR ghost rows, baked by the next neighbor rebuild.
        if (special_bonds_)
        {
            special_exclusions_k<<<blocks_for(cap), kBlock, 0, st>>>(a.nspecial, a.special, a.maxspecial, counts_[s],
                                                                     cap, tags, rows, excl_partners_[s], excl_fill_[s]);
            ghost_exclusions_k<<<blocks_for(cap), kBlock, 0, st>>>(a.maxspecial, counts_[s], cap, excl_partners_[s],
                                                                   excl_fill_[s], F.force_fault);
            ATV_CUDA_CHECK(cudaGetLastError());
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
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fx, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fy, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.atoms.fz, 0, rows * sizeof(fixed_t), st));
        ATV_CUDA_CHECK(cudaMemsetAsync(F.scalars, 0, sizeof(SystemScalars), st));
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
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream_(s)));
        cuda::throw_if_force_fault(frames_[s]);
        SystemScalars sc{};
        ATV_CUDA_CHECK(cudaMemcpy(&sc, frames_[s].scalars, sizeof(SystemScalars), cudaMemcpyDeviceToHost));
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
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&excl_offsets_[s], (cap + 1) * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&excl_partners_[s], static_cast<std::size_t>(cap) * MS * sizeof(int)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&excl_fill_[s], cap * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(excl_partners_[s], 0xff, static_cast<std::size_t>(cap) * MS * sizeof(int)));
        stride_offsets_k<<<blocks_for(cap + 1), kBlock>>>(excl_offsets_[s], cap, MS);
        ATV_CUDA_CHECK(cudaGetLastError());
        pair_[s]->enable_full_exclusions(); // full 1-2/1-3/1-4 exclusion
    }
    special_bonds_ = true;
    build_pairs_(); // rebuild with exclusions; publish the device lists
    synchronize();
}

} // namespace ATV::cuda::md
