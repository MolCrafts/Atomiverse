/// @file cuda/frame/transfer.cu
/// @brief cpu::to_cuda(), cuda::to_cpu(), cuda::destroy() implementations.
///
/// Implements host<->device conversion through the CUDA precision contract
/// (cuda/frame/types.cuh): coordinates are split into primary + correction,
/// velocities and masses stay in integration precision, charges in force
/// precision, and forces are encoded as fixed point. The host cpu::Frame is
/// blocks+meta+box: per-atom columns are read via span(kAtom_*), the
/// per-frame scalars are gathered from / scattered to typed meta through the
/// device-resident SystemScalars bundle, and the cell is frame.box.

// NOTE (topology representation): CUDA kernels do not read per-atom topology —
// the single-GPU path consumes the flat BondList/AngleList/DihedralList, so
// cpu::to_cuda re-flattens from the CPU per-atom layout on every transfer. The
// multi-GPU path additionally carries the per-atom SoA for migration. See
// cuda/frame/frame.cuh.

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/system_scalars.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <vector>

namespace ATV
{

using cuda::fixed_t;
using cuda::geom_t;
using cuda::pos_t;

// -- Conversion helpers -----------------------------------------------
//
// cpu::Frame stores per-atom positions/velocities as StorageReal and forces as
// AccReal (double). Each device column has its contract type; a column whose
// type differs from the host tier converts through a temporary buffer.

namespace
{

// A partition reserves rows before its halo exists; its count stays zero
// until the device resolves the per-atom tag lists. A whole frame uploads
// already-resolved rows with count == capacity.
void reserve_tuples(std::size_t capacity, int count, int*& device_count, std::initializer_list<int**> columns)
{
    if (!capacity)
        return;
    if (capacity > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("CUDA bonded list exceeds the local row range");
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device_count, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemcpy(device_count, &count, sizeof(int), cudaMemcpyHostToDevice));
    for (auto* column : columns)
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(column, capacity * sizeof(int)));
}

/// @brief Copy a host column (tier H) to a device column of type D.
template <typename D, typename H>
void copy_h2d(D* d_dst, const H* h_src, std::size_t n)
{
    if constexpr (std::is_same_v<D, H>)
    {
        ATV_CUDA_CHECK(cudaMemcpy(d_dst, h_src, n * sizeof(D), cudaMemcpyHostToDevice));
    }
    else
    {
        std::vector<D> tmp(n);
        for (std::size_t i = 0; i < n; ++i)
            tmp[i] = static_cast<D>(h_src[i]);
        ATV_CUDA_CHECK(cudaMemcpy(d_dst, tmp.data(), n * sizeof(D), cudaMemcpyHostToDevice));
    }
}

/// @brief Copy a device column of type D to a host column (tier H).
///
/// A device type narrower than the host's holds the caller's value rounded.
/// Where the device still holds exactly that rounding, nothing has changed the
/// value and the host keeps its own: a run does not round what it only read.
template <typename H, typename D>
void copy_d2h(H* h_dst, const D* d_src, int n)
{
    if constexpr (std::is_same_v<D, H>)
    {
        ATV_CUDA_CHECK(cudaMemcpy(h_dst, d_src, n * sizeof(D), cudaMemcpyDeviceToHost));
    }
    else
    {
        std::vector<D> tmp(n);
        ATV_CUDA_CHECK(cudaMemcpy(tmp.data(), d_src, n * sizeof(D), cudaMemcpyDeviceToHost));
        if constexpr (std::is_integral_v<H> && sizeof(H) < sizeof(D))
        {
            for (D value : tmp)
            {
                if (value < std::numeric_limits<H>::min() || value > std::numeric_limits<H>::max())
                    throw std::overflow_error("cuda::to_cpu: atom tag exceeds host TagInt range");
            }
        }
        for (int i = 0; i < n; ++i)
        {
            if (static_cast<D>(h_dst[i]) != tmp[i])
                h_dst[i] = static_cast<H>(tmp[i]);
        }
    }
}

/// @brief Split a host coordinate column into device primary + correction.
template <typename H>
void upload_position(pos_t* d_primary, pos_t* d_correction, const H* h_src, int n)
{
    std::vector<pos_t> hi(n);
    std::vector<pos_t> lo(n, static_cast<pos_t>(0));
    for (int i = 0; i < n; ++i)
        cuda::split_position(static_cast<cuda::mixed_t>(h_src[i]), hi[i], lo[i]);
    ATV_CUDA_CHECK(cudaMemcpy(d_primary, hi.data(), n * sizeof(pos_t), cudaMemcpyHostToDevice));
    if constexpr (cuda::kPositionCorrection)
        ATV_CUDA_CHECK(cudaMemcpy(d_correction, lo.data(), n * sizeof(pos_t), cudaMemcpyHostToDevice));
}

/// @brief Reconstruct a device coordinate column on the host. A coordinate the
///        device still holds as uploaded stays as the caller gave it, as in
///        `copy_d2h`.
template <typename H>
void download_position(H* h_dst, const pos_t* d_primary, const pos_t* d_correction, int n)
{
    std::vector<pos_t> hi(n);
    std::vector<pos_t> lo(n, static_cast<pos_t>(0));
    ATV_CUDA_CHECK(cudaMemcpy(hi.data(), d_primary, n * sizeof(pos_t), cudaMemcpyDeviceToHost));
    if constexpr (cuda::kPositionCorrection)
        ATV_CUDA_CHECK(cudaMemcpy(lo.data(), d_correction, n * sizeof(pos_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
    {
        pos_t primary = 0;
        auto correction = static_cast<pos_t>(0);
        cuda::split_position(static_cast<cuda::mixed_t>(h_dst[i]), primary, correction);
        if (primary != hi[i] || correction != lo[i])
            h_dst[i] = static_cast<H>(cuda::load_position(hi.data(), lo.data(), i));
    }
}

/// @brief Decode a device fixed-point force column on the host.
template <typename H>
void download_force(H* h_dst, const fixed_t* d_src, int n)
{
    std::vector<fixed_t> tmp(n);
    ATV_CUDA_CHECK(cudaMemcpy(tmp.data(), d_src, n * sizeof(fixed_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        h_dst[i] = static_cast<H>(cuda::decode_force<double>(tmp[i]));
}

/// @brief Read a serializable double meta value, or 0 when absent.
double meta_or_zero(const cpu::Frame& f, const MetaKey<double>& k)
{
    return f.meta.contains(k.key) ? f.meta.get(k) : 0.0;
}

/// @brief Write a double meta value, inserting the key if it does not exist.
void meta_put(cpu::Frame& f, const MetaKey<double>& k, double v)
{
    if (f.meta.contains(k.key))
    {
        f.meta.set(k, v);
    }
    else
    {
        f.meta.insert(k, v);
    }
}

/// @brief Read an int topology stride from meta, or 0 when absent.
int stride_or_zero(const cpu::Frame& f, const MetaKey<std::int64_t>& k)
{
    return f.meta.contains(k.key) ? static_cast<int>(f.meta.get(k)) : 0;
}

/// @brief Gather the host frame's per-frame scalars into a SystemScalars.
SystemScalars gather_scalars(const cpu::Frame& f)
{
    SystemScalars sc{};
    sc.energy = meta_or_zero(f, kEnergy);
    sc.energy_pair = meta_or_zero(f, kEnergyPair);
    sc.energy_bond = meta_or_zero(f, kEnergyBond);
    sc.energy_angle = meta_or_zero(f, kEnergyAngle);
    sc.energy_dihedral = meta_or_zero(f, kEnergyDihedral);
    sc.energy_improper = meta_or_zero(f, kEnergyImproper);
    sc.energy_charging_work = meta_or_zero(f, kEnergyChargingWork);
    sc.kinetic = meta_or_zero(f, kKinetic);
    sc.conserved = meta_or_zero(f, kConserved);
    sc.thermostat_energy = meta_or_zero(f, kThermostatEnergy);
    if (f.meta.contains(kStress.key))
    {
        const auto& s = f.meta.get(kStress);
        for (int i = 0; i < 6; ++i)
            sc.stress[i] = s[i];
    }
    if (f.meta.contains(kStressKinetic.key))
    {
        const auto& s = f.meta.get(kStressKinetic);
        for (int i = 0; i < 6; ++i)
            sc.stress_kinetic[i] = s[i];
    }
    return sc;
}

/// @brief Scatter a SystemScalars back into the host frame's typed meta.
void scatter_scalars(cpu::Frame& f, const SystemScalars& sc)
{
    meta_put(f, kEnergy, sc.energy);
    meta_put(f, kEnergyPair, sc.energy_pair);
    meta_put(f, kEnergyBond, sc.energy_bond);
    meta_put(f, kEnergyAngle, sc.energy_angle);
    meta_put(f, kEnergyDihedral, sc.energy_dihedral);
    meta_put(f, kEnergyImproper, sc.energy_improper);
    meta_put(f, kEnergyChargingWork, sc.energy_charging_work);
    meta_put(f, kKinetic, sc.kinetic);
    meta_put(f, kConserved, sc.conserved);
    meta_put(f, kThermostatEnergy, sc.thermostat_energy);
    MetaF64x6 stress{};
    MetaF64x6 stress_kin{};
    for (int i = 0; i < 6; ++i)
    {
        stress[i] = sc.stress[i];
        stress_kin[i] = sc.stress_kinetic[i];
    }
    if (f.meta.contains(kStress.key))
    {
        f.meta.set(kStress, stress);
    }
    else
    {
        f.meta.insert(kStress, stress);
    }
    if (f.meta.contains(kStressKinetic.key))
    {
        f.meta.set(kStressKinetic, stress_kin);
    }
    else
    {
        f.meta.insert(kStressKinetic, stress_kin);
    }
}

} // anonymous namespace

// -- cpu::to_cuda ----------------------------------------------------

namespace cpu
{

namespace
{
/// Device rows of the tuples in tuple order, one column per position and one
/// for the topology type `t`.
struct FlatTopology
{
    std::vector<int> bond_i, bond_j, bond_t;
    std::vector<int> ang_i, ang_j, ang_k, ang_t;
    std::vector<int> dih_i, dih_j, dih_k, dih_l, dih_t;
    std::vector<int> imp_i, imp_j, imp_k, imp_l, imp_t;
};

/// Resolve the per-atom topology of `frame`, stored as tags, to rows.
FlatTopology flatten_topology(const Frame& frame)
{
    // Per-atom topology stores global tags. Flat CUDA topology indexes
    // these exact uploaded rows; atom order can be unrelated to tag order.
    const int n = frame.nlocal();
    const auto tags = frame.span(kAtom_tag);
    const auto& index = frame.meta.get(kTagIndex);
    // A complete index that maps every local tag back to its own row
    // also proves uniqueness. Raw column edits can leave it stale.
    bool current = index.size() == static_cast<std::size_t>(n);
    for (int i = 0; current && i < n; ++i)
    {
        const auto it = index.find(tags[i]);
        current = it != index.end() && it->second == i;
    }
    TagIndex rebuilt;
    if (!current)
    {
        rebuilt.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            if (!rebuilt.emplace(tags[i], i).second)
                throw std::runtime_error("cpu::to_cuda: duplicate atom tag " + std::to_string(tags[i]));
        }
    }
    const auto& rows = current ? index : rebuilt;
    const auto device_row = [&](TagInt tag) {
        const auto it = rows.find(tag);
        if (it == rows.end())
        {
            throw std::runtime_error("cpu::to_cuda: unresolved topology tag " + std::to_string(tag) +
                                     "; upload the complete bonded frame");
        }
        return it->second;
    };
    FlatTopology flat;
    if (frame.has_bonded())
    {
        const int MB = stride_or_zero(frame, kBondPerAtom);
        const int MA = stride_or_zero(frame, kAnglePerAtom);
        const int MD = stride_or_zero(frame, kDihedralPerAtom);
        const auto num_bond = frame.span(kAtom_num_bond);
        const auto bond_atom = frame.span(kAtom_bond_atom);
        const auto bond_type = frame.span(kAtom_bond_type);
        const auto num_angle = frame.span(kAtom_num_angle);
        const auto angle_atom = frame.span(kAtom_angle_atom);
        const auto angle_type = frame.span(kAtom_angle_type);
        const auto num_dihedral = frame.span(kAtom_num_dihedral);
        const auto dihedral_atom = frame.span(kAtom_dihedral_atom);
        const auto dihedral_type = frame.span(kAtom_dihedral_type);
        for (int i = 0; i < n; ++i)
        {
            const int nb = num_bond[i];
            for (int m = 0; m < nb; ++m)
            {
                flat.bond_i.push_back(i);
                flat.bond_j.push_back(device_row(bond_atom[i * MB + m]));
                flat.bond_t.push_back(bond_type[i * MB + m]);
            }
            const int na = num_angle[i];
            for (int m = 0; m < na; ++m)
            {
                flat.ang_i.push_back(device_row(angle_atom[i * 2 * MA + 2 * m + 0]));
                flat.ang_j.push_back(i);
                flat.ang_k.push_back(device_row(angle_atom[i * 2 * MA + 2 * m + 1]));
                flat.ang_t.push_back(angle_type[i * MA + m]);
            }
            const int nd = num_dihedral[i];
            for (int m = 0; m < nd; ++m)
            {
                flat.dih_i.push_back(device_row(dihedral_atom[i * 3 * MD + 3 * m + 0]));
                flat.dih_j.push_back(i);
                flat.dih_k.push_back(device_row(dihedral_atom[i * 3 * MD + 3 * m + 1]));
                flat.dih_l.push_back(device_row(dihedral_atom[i * 3 * MD + 3 * m + 2]));
                flat.dih_t.push_back(dihedral_type[i * MD + m]);
            }
        }
        // Impropers: the same (i, owner, k, l) row layout as dihedrals.
        const int MI = stride_or_zero(frame, kImproperPerAtom);
        if (MI > 0)
        {
            const auto num_improper = frame.span(kAtom_num_improper);
            const auto improper_atom = frame.span(kAtom_improper_atom);
            const auto improper_type = frame.span(kAtom_improper_type);
            for (int i = 0; i < n; ++i)
            {
                for (int m = 0; m < num_improper[i]; ++m)
                {
                    const auto* row = &improper_atom[i * 3 * MI + 3 * m];
                    flat.imp_i.push_back(device_row(row[0]));
                    flat.imp_j.push_back(i);
                    flat.imp_k.push_back(device_row(row[1]));
                    flat.imp_l.push_back(device_row(row[2]));
                    flat.imp_t.push_back(improper_type[i * MI + m]);
                }
            }
        }
    }
    return flat;
}
} // namespace

cuda::Frame to_cuda(const Frame& frame, int capacity)
{
    int n = frame.nlocal();
    // Per-atom arrays are allocated to `cap` (>= n) so multi-GPU halo ghosts
    // can be appended in [n_local, cap) without reallocation; only n values are
    // copied. cap == n for the default single-GPU path.
    int cap = (capacity > n) ? capacity : n;
    cuda::Frame d{};
    bool complete = false;
    const ATV::detail::ScopeExit allocation([&] {
        if (!complete)
            cuda::destroy(d);
    });

    const FlatTopology flat = flatten_topology(frame);

    // Host-cached metadata. Single-GPU defaults for the domain-decomposition
    // counts: all atoms owned, no ghosts, capacity == atom count. A multi-GPU
    // driver overrides n_local_/n_ghost_/capacity_ when it materializes a
    // subdomain frame with halo headroom.
    d.n_atoms_ = n;
    d.n_local_ = n;
    d.n_ghost_ = 0;
    d.capacity_ = cap;
    d.n_bonds_ = static_cast<int>(flat.bond_i.size());
    d.n_angles_ = static_cast<int>(flat.ang_i.size());
    d.n_dihedrals_ = static_cast<int>(flat.dih_i.size());
    d.n_impropers_ = static_cast<int>(flat.imp_i.size());

    // Scalar metadata on device
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.d_size, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemcpy(d.atoms.d_size, &n, sizeof(int), cudaMemcpyHostToDevice));

    // Per-atom arrays (contract types) — allocated to `cap` for ghost headroom.
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.x, cap * sizeof(pos_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.y, cap * sizeof(pos_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.z, cap * sizeof(pos_t)));
    if constexpr (cuda::kPositionCorrection)
    {
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.x_corr, cap * sizeof(pos_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.y_corr, cap * sizeof(pos_t)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.z_corr, cap * sizeof(pos_t)));
        // Ghost headroom rows carry no correction until an owner moves in.
        ATV_CUDA_CHECK(cudaMemset(d.atoms.x_corr, 0, cap * sizeof(pos_t)));
        ATV_CUDA_CHECK(cudaMemset(d.atoms.y_corr, 0, cap * sizeof(pos_t)));
        ATV_CUDA_CHECK(cudaMemset(d.atoms.z_corr, 0, cap * sizeof(pos_t)));
    }
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.vx, cap * sizeof(cuda::mixed_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.vy, cap * sizeof(cuda::mixed_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.vz, cap * sizeof(cuda::mixed_t)));
    // One block fx|fy|fz (stride = capacity) so a step clears it at once.
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.fx, 3 * cap * sizeof(fixed_t)));
    d.atoms.fy = d.atoms.fx + cap;
    d.atoms.fz = d.atoms.fx + 2 * cap;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.mass, cap * sizeof(cuda::mixed_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.charge, cap * sizeof(cuda::force_t)));
    // The identity columns exist on the device only when the host Frame
    // carries them (`atom_field_how_to`); a consumer checks for null.
    const bool has_type = frame.has("atoms", kAtom_type.key);
    const bool has_species = frame.has("atoms", kAtom_atomic_number.key);
    if (has_type)
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.type, cap * sizeof(int)));
    if (has_species)
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.atomic_number, cap * sizeof(int)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.tag, cap * sizeof(std::int64_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.image, 3 * cap * sizeof(ImageInt)));

    // System scalars: gather the host frame's typed meta into one
    // device-resident SystemScalars struct.
    SystemScalars host_scalars = gather_scalars(frame);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.scalars, sizeof(SystemScalars)));
    ATV_CUDA_CHECK(cudaMemcpy(d.scalars, &host_scalars, sizeof(SystemScalars), cudaMemcpyHostToDevice));
    const cuda::ForceFault clean_fault{};
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.force_fault, sizeof(cuda::ForceFault)));
    ATV_CUDA_CHECK(cudaMemcpy(d.force_fault, &clean_fault, sizeof(cuda::ForceFault), cudaMemcpyHostToDevice));

    upload_position(d.atoms.x, d.atoms.x_corr, frame.span(kAtom_x).data(), n);
    upload_position(d.atoms.y, d.atoms.y_corr, frame.span(kAtom_y).data(), n);
    upload_position(d.atoms.z, d.atoms.z_corr, frame.span(kAtom_z).data(), n);
    copy_h2d(d.atoms.vx, frame.span(kAtom_vx).data(), n);
    copy_h2d(d.atoms.vy, frame.span(kAtom_vy).data(), n);
    copy_h2d(d.atoms.vz, frame.span(kAtom_vz).data(), n);
    copy_h2d(d.atoms.mass, frame.span(kAtom_mass).data(), n);
    copy_h2d(d.atoms.charge, frame.span(kAtom_charge).data(), n);
    if (has_type)
    {
        ATV_CUDA_CHECK(
            cudaMemcpy(d.atoms.type, frame.span(kAtom_type).data(), n * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (has_species)
    {
        ATV_CUDA_CHECK(cudaMemcpy(d.atoms.atomic_number, frame.span(kAtom_atomic_number).data(), n * sizeof(int),
                                  cudaMemcpyHostToDevice));
    }
    copy_h2d(d.atoms.tag, frame.span(kAtom_tag).data(), n);
    ATV_CUDA_CHECK(
        cudaMemcpy(d.atoms.image, frame.span(kAtom_image).data(), 3 * n * sizeof(ImageInt), cudaMemcpyHostToDevice));

    ATV_CUDA_CHECK(cudaMemset(d.atoms.fx, 0, 3 * cap * sizeof(fixed_t)));

    // Box: 3x3 row-major on device (geometry precision)
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.box, 9 * sizeof(geom_t)));
    geom_t box_data[9];
    const Mat3& cell = frame.box.cell();
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            box_data[i * 3 + j] = static_cast<geom_t>(cell(i, j));
    }
    ATV_CUDA_CHECK(cudaMemcpy(d.box, box_data, 9 * sizeof(geom_t), cudaMemcpyHostToDevice));

    auto upload = [](int* dst, const std::vector<int>& rows) {
        if (!rows.empty())
            copy_h2d(dst, rows.data(), rows.size());
    };
    reserve_tuples(flat.bond_t.size(), d.n_bonds_, d.bonds.n_bonds, {&d.bonds.atomi, &d.bonds.atomj, &d.bonds.type});
    upload(d.bonds.atomi, flat.bond_i);
    upload(d.bonds.atomj, flat.bond_j);
    upload(d.bonds.type, flat.bond_t);
    reserve_tuples(flat.ang_t.size(), d.n_angles_, d.angles.n_angles,
                   {&d.angles.atomi, &d.angles.atomj, &d.angles.atomk, &d.angles.type});
    upload(d.angles.atomi, flat.ang_i);
    upload(d.angles.atomj, flat.ang_j);
    upload(d.angles.atomk, flat.ang_k);
    upload(d.angles.type, flat.ang_t);
    reserve_tuples(flat.dih_t.size(), d.n_dihedrals_, d.dihedrals.n_dihedrals,
                   {&d.dihedrals.atomi, &d.dihedrals.atomj, &d.dihedrals.atomk, &d.dihedrals.atoml, &d.dihedrals.type});
    upload(d.dihedrals.atomi, flat.dih_i);
    upload(d.dihedrals.atomj, flat.dih_j);
    upload(d.dihedrals.atomk, flat.dih_k);
    upload(d.dihedrals.atoml, flat.dih_l);
    upload(d.dihedrals.type, flat.dih_t);
    reserve_tuples(flat.imp_t.size(), d.n_impropers_, d.impropers.n_impropers,
                   {&d.impropers.atomi, &d.impropers.atomj, &d.impropers.atomk, &d.impropers.atoml, &d.impropers.type});
    upload(d.impropers.atomi, flat.imp_i);
    upload(d.impropers.atomj, flat.imp_j);
    upload(d.impropers.atomk, flat.imp_k);
    upload(d.impropers.atoml, flat.imp_l);
    upload(d.impropers.type, flat.imp_t);

    // Whole-frame shells are built on the complete bond graph, including
    // 1-4 paths without a dihedral. Shell partners remain tags.
    if (frame.has_bonded())
    {
        int MS = stride_or_zero(frame, kMaxSpecial);
        // reserve_topology can allocate shell storage before any graph walk.
        // Do not publish those empty rows as a resolved special list.
        if (MS > 0)
        {
            const auto counts = frame.span(kAtom_nspecial);
            for (int row : flat.bond_i)
            {
                if (counts(row, 0) == 0)
                {
                    MS = 0;
                    break;
                }
            }
        }
        d.atoms.maxspecial = MS;
        if (MS > 0 && n > 0)
        {
            const std::size_t ns_n = static_cast<std::size_t>(cap) * 3;
            const std::size_t sp_n = static_cast<std::size_t>(cap) * static_cast<std::size_t>(MS);
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.nspecial, ns_n * sizeof(int)));
            ATV_CUDA_CHECK(cudaMemset(d.atoms.nspecial, 0, ns_n * sizeof(int)));
            ATV_CUDA_CHECK(cudaMemcpy(d.atoms.nspecial, frame.span(kAtom_nspecial).data(),
                                      static_cast<std::size_t>(n) * 3 * sizeof(int), cudaMemcpyHostToDevice));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d.atoms.special, sp_n * sizeof(std::int64_t)));
            ATV_CUDA_CHECK(cudaMemset(d.atoms.special, 0, sp_n * sizeof(std::int64_t)));
            copy_h2d(d.atoms.special, frame.span(kAtom_special).data(), static_cast<std::size_t>(n) * MS);
        }
    }

    // A pageable copy returns once its source is staged, not once the bytes
    // are on the device. Streams made with cudaStreamNonBlocking do not wait
    // for the default stream, so the Frame is handed out only when it is there.
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    complete = true;
    return d;
}

} // namespace cpu

// -- cuda::to_cpu / cuda::destroy ------------------------------------

namespace cuda
{

namespace
{
__global__ void store_forces_k(fixed_t* fx, fixed_t* fy, fixed_t* fz, ForceFault* fault, const double* gx,
                               const double* gy, const double* gz, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    store_force(fx, i, gx[i], fault);
    store_force(fy, i, gy[i], fault);
    store_force(fz, i, gz[i], fault);
}
} // namespace

void store_forces(Frame& frame, const double* fx, const double* fy, const double* fz, int n, void* stream)
{
    if (n <= 0)
        return;
    constexpr int block = 256;
    store_forces_k<<<(n + block - 1) / block, block, 0, static_cast<cudaStream_t>(stream)>>>(
        frame.atoms.fx, frame.atoms.fy, frame.atoms.fz, frame.force_fault, fx, fy, fz, n);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void throw_if_force_fault(const Frame& frame)
{
    if (frame.force_fault == nullptr)
        return;
    ForceFault fault{};
    ATV_CUDA_CHECK(cudaMemcpy(&fault, frame.force_fault, sizeof(ForceFault), cudaMemcpyDeviceToHost));
    if (fault.kinds == 0)
        return;
    if (fault.kinds & ForceFault::kScc)
    {
        switch (fault.scc_status)
        {
        case -5:
            throw std::runtime_error("GFN1: invalid SCC residual");
        case -4:
            throw std::runtime_error("GFN1: SCC did not converge in the iteration budget");
        case -1:
            throw std::runtime_error("GFN1: invalid geometry or changed species");
        case -2:
            throw std::runtime_error("GFN1: overlap is not positive definite");
        default:
            throw std::runtime_error("GFN1: invalid spectrum or density, status " + std::to_string(fault.scc_status));
        }
    }
    long long tag = fault.tag;
    if (tag < 0 && fault.row >= 0 && frame.atoms.tag != nullptr)
    {
        std::int64_t row_tag = -1;
        ATV_CUDA_CHECK(cudaMemcpy(&row_tag, frame.atoms.tag + fault.row, sizeof(std::int64_t), cudaMemcpyDeviceToHost));
        tag = row_tag;
    }
    std::string what;
    if (fault.kinds & ForceFault::kConversion)
        what = "a force is NaN/Inf or exceeds the fixed-point range";
    if (fault.kinds & ForceFault::kAccumulation)
        what += std::string(what.empty() ? "" : "; ") + "a fixed-point force sum exceeded its range";
    if (fault.kinds & ForceFault::kFourierAngle)
        what += std::string(what.empty() ? "" : "; ") + "AngleFourier requires two finite nonzero legs";
    if (fault.kinds & ForceFault::kSoftOverlap)
        what += std::string(what.empty() ? "" : "; ") + "coincident interacting sites require positive softening";
    if (fault.kinds & ForceFault::kMolecule)
    {
        what += std::string(what.empty() ? "" : "; ") + "D3Zero requires Z=1..103, distinct finite positions and "
                                                        "an isolated padded box";
    }
    if (fault.kinds & ForceFault::kFeneExpandInvalid)
        what += std::string(what.empty() ? "" : "; ") + "BondFeneExpand: invalid bond type or singular geometry";
    if (fault.kinds & ForceFault::kFeneExpandStretch)
        what += std::string(what.empty() ? "" : "; ") + "BondFeneExpand: overstretched bond (q <= -3)";
    if (fault.kinds & ForceFault::kNddoForce)
        what += std::string(what.empty() ? "" : "; ") + "CUDA NDDO analytic force assembly failed";
    if (fault.kinds & ForceFault::kBond)
        what += std::string(what.empty() ? "" : "; ") + "a FENE bond length reached R0";
    if (fault.kinds & ForceFault::kCapacity)
    {
        throw std::runtime_error(
            "CUDA neighbor fault: the cluster pair reserve is too small; a "
            "rebuild needed " +
            std::to_string(fault.required) + " entries; call NeighborList::set_cluster_pair_capacity(" +
            std::to_string(fault.required) + ") or reserve more" +
            (fault.step >= 0 ? " (integration refused at step " + std::to_string(fault.step) + ")" : std::string()) +
            ". The device state is frozen at that step.");
    }
    // A reserve overflow drops rows (unsent migrants, unlanded ghosts), so a
    // missing bonded partner recorded after it is its consequence: report
    // the cause.
    if (fault.kinds & ForceFault::kDomainReserve)
    {
        throw std::runtime_error(
            "CUDA multi-GPU fault: a halo or migration reserve is too small (" + std::to_string(fault.required) +
            " rows needed); partition with a larger ghost_headroom "
            "(subdomain rows, halo transfers) or migrate_headroom "
            "(migration transfers)" +
            (fault.step >= 0 ? " (integration refused at step " + std::to_string(fault.step) + ")" : std::string()) +
            ". The device state is frozen at that step.");
    }
    if (fault.kinds & ForceFault::kHalo)
    {
        throw std::runtime_error("CUDA multi-GPU fault: a bonded partner of local row " + std::to_string(fault.row) +
                                 " is missing from its subdomain's owned and ghost rows; check "
                                 "the global tags and widen the halo (cutoff + skin) past the "
                                 "longest bonded interaction. The device state is frozen.");
    }
    if (fault.kinds & ForceFault::kConstraint)
    {
        throw std::runtime_error(
            "CUDA constraint fault: a SETTLE/RATTLE constraint could not be "
            "satisfied (unconverged iteration, singular system, or a "
            "degenerate / out-of-plane molecule) at atom tag " +
            std::to_string(tag) +
            (fault.step >= 0 ? ", integration refused at step " + std::to_string(fault.step) : std::string()) +
            ". An unsatisfied constraint is a corrupted molecule, not an "
            "approximation; the device state is frozen at that step.");
    }
    throw std::runtime_error("CUDA force fault: " + what + " (|F| must stay below " +
                             std::to_string(kFixedLimit * kForceFixedResolution) + " in run force units); atom tag " +
                             std::to_string(tag) +
                             (fault.step >= 0 ? ", integration refused at step " + std::to_string(fault.step)
                                              : std::string(", detected after force evaluation")) +
                             ". The device state is invalid; check for overlapping atoms or an "
                             "unstable time step.");
}

void update_inputs(const cpu::Frame& src, Frame& dst, InputChange changes)
{
    if (has_input_change(changes, InputChange::Identity) || src.nlocal() != dst.n_atoms())
        throw std::invalid_argument("CUDA input update requires unchanged identity");
    const int n = dst.n_atoms();
    if (has_input_change(changes, InputChange::Geometry))
    {
        upload_position(dst.atoms.x, dst.atoms.x_corr, src.span(kAtom_x).data(), n);
        upload_position(dst.atoms.y, dst.atoms.y_corr, src.span(kAtom_y).data(), n);
        upload_position(dst.atoms.z, dst.atoms.z_corr, src.span(kAtom_z).data(), n);
        ATV_CUDA_CHECK(cudaMemcpy(dst.atoms.image, src.span(kAtom_image).data(), 3 * n * sizeof(ImageInt),
                                  cudaMemcpyHostToDevice));
    }
    if (has_input_change(changes, InputChange::Velocity))
    {
        copy_h2d(dst.atoms.vx, src.span(kAtom_vx).data(), n);
        copy_h2d(dst.atoms.vy, src.span(kAtom_vy).data(), n);
        copy_h2d(dst.atoms.vz, src.span(kAtom_vz).data(), n);
    }
    if (has_input_change(changes, InputChange::Charge))
        copy_h2d(dst.atoms.charge, src.span(kAtom_charge).data(), n);
    if (has_input_change(changes, InputChange::Cell))
    {
        geom_t cell[9];
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                cell[3 * i + j] = src.box.cell()(i, j);
        }
        ATV_CUDA_CHECK(cudaMemcpy(dst.box, cell, sizeof(cell), cudaMemcpyHostToDevice));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr)); // as in cpu::to_cuda
}

void to_cpu(const Frame& src, cpu::Frame& dst, bool copy_forces)
{
    throw_if_force_fault(src);
    int n = dst.nlocal();

    download_position(dst.span(kAtom_x).data(), src.atoms.x, src.atoms.x_corr, n);
    download_position(dst.span(kAtom_y).data(), src.atoms.y, src.atoms.y_corr, n);
    download_position(dst.span(kAtom_z).data(), src.atoms.z, src.atoms.z_corr, n);
    // A column the caller did not give was only carried along by the run, so
    // it stays `Column::unset`.
    auto& atoms = dst.block("atoms");
    const auto carry = [&](const auto& key, auto&& download) {
        const bool unset = atoms.unset(key.key);
        download(dst.span(key).data());
        if (unset)
            atoms.mark_unset(key.key);
    };
    carry(kAtom_vx, [&](auto* v) { copy_d2h(v, src.atoms.vx, n); });
    carry(kAtom_vy, [&](auto* v) { copy_d2h(v, src.atoms.vy, n); });
    carry(kAtom_vz, [&](auto* v) { copy_d2h(v, src.atoms.vz, n); });
    if (copy_forces)
    {
        download_force(dst.span(kAtom_fx).data(), src.atoms.fx, n);
        download_force(dst.span(kAtom_fy).data(), src.atoms.fy, n);
        download_force(dst.span(kAtom_fz).data(), src.atoms.fz, n);
    }

    // Global atom tags — round-trip so they survive a device round trip (used
    // by multi-GPU gather/migration to identify atoms after they move between
    // subdomains; previously only copied H2D, leaving stale host tags on D2H).
    if (src.atoms.tag)
        carry(kAtom_tag, [&](auto* tag) { copy_d2h(tag, src.atoms.tag, n); });

    // Per-atom partial charge. A component that assigns `atoms.charge` itself
    // says so (`Component::updates_owned_charges`); see `Backend::retrieve`.
    if (src.atoms.charge_result)
    {
        copy_d2h(dst.span(kAtom_charge).data(), src.atoms.charge_result, n);
    }
    else if (src.atoms.charge)
    {
        carry(kAtom_charge, [&](auto* q) { copy_d2h(q, src.atoms.charge, n); });
    }

    // Per-atom PBC image counts (mutable: updated as atoms cross box faces).
    // Counts the caller did not give are a result only once an atom crossed a
    // face, as in `cpu::md::wrap_owned`.
    if (src.atoms.image)
    {
        const bool no_images = atoms.unset(kAtom_image.key);
        ImageInt* image = dst.span(kAtom_image).data();
        const auto count = 3 * static_cast<std::size_t>(n);
        ATV_CUDA_CHECK(cudaMemcpy(image, src.atoms.image, count * sizeof(ImageInt), cudaMemcpyDeviceToHost));
        if (no_images && std::all_of(image, image + count, [](ImageInt shift) { return shift == 0; }))
            atoms.mark_unset(kAtom_image.key);
    }

    // System scalars: read the device SystemScalars back and scatter into the
    // host frame's typed meta.
    if (src.scalars)
    {
        SystemScalars host_scalars{};
        ATV_CUDA_CHECK(cudaMemcpy(&host_scalars, src.scalars, sizeof(SystemScalars), cudaMemcpyDeviceToHost));
        scatter_scalars(dst, host_scalars);
    }

    // Box (may have changed via Deform or Barostat)
    if (src.box)
    {
        geom_t box_data[9];
        ATV_CUDA_CHECK(cudaMemcpy(box_data, src.box, 9 * sizeof(geom_t), cudaMemcpyDeviceToHost));
        Mat3 m;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
                m(i, j) = static_cast<AccReal>(box_data[i * 3 + j]);
        }
        dst.box.set_cell(m);
    }
}

void materialize_per_atom_bonded(Frame& d, const cpu::Frame& src)
{
    const int n = src.nlocal();
    const int cap = d.capacity_;
    // Adopt the source frame's runtime topology strides (from typed meta);
    // downstream kernel launches and migration copies read them back off
    // d.atoms. Absent strides (bonded-free frame) default to 0.
    const int MB = stride_or_zero(src, kBondPerAtom);
    const int MA = stride_or_zero(src, kAnglePerAtom);
    const int MD = stride_or_zero(src, kDihedralPerAtom);
    const int MS = stride_or_zero(src, kMaxSpecial);
    // A partition may acquire bonds on migration even if it owns none yet.
    if (!d.bonds.n_bonds)
    {
        reserve_tuples(static_cast<std::size_t>(cap) * MB, 0, d.bonds.n_bonds,
                       {&d.bonds.atomi, &d.bonds.atomj, &d.bonds.type});
    }
    if (!d.angles.n_angles)
    {
        reserve_tuples(static_cast<std::size_t>(cap) * MA, 0, d.angles.n_angles,
                       {&d.angles.atomi, &d.angles.atomj, &d.angles.atomk, &d.angles.type});
    }
    if (!d.dihedrals.n_dihedrals)
    {
        reserve_tuples(
            static_cast<std::size_t>(cap) * MD, 0, d.dihedrals.n_dihedrals,
            {&d.dihedrals.atomi, &d.dihedrals.atomj, &d.dihedrals.atomk, &d.dihedrals.atoml, &d.dihedrals.type});
    }
    d.atoms.bond_per_atom = MB;
    d.atoms.angle_per_atom = MA;
    d.atoms.dihedral_per_atom = MD;
    d.atoms.maxspecial = MS;
    auto alloc_i = [](int*& p, std::size_t rows) {
        if (rows == 0)
        {
            p = nullptr; // stride 0 (bonded-free): no wide array to allocate
            return;
        }
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p, rows * sizeof(int)));
        ATV_CUDA_CHECK(cudaMemset(p, 0, rows * sizeof(int)));
    };
    auto alloc_t = [](std::int64_t*& p, std::size_t rows) {
        if (rows == 0)
        {
            p = nullptr;
            return;
        }
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p, rows * sizeof(std::int64_t)));
        ATV_CUDA_CHECK(cudaMemset(p, 0, rows * sizeof(std::int64_t)));
    };
    // Allocate to capacity (+ zero) so ghost/headroom rows are inert (num_*=0)
    // until a halo/migrate fills them. Per-atom storage is row-major [cap, cols].
    const auto c = static_cast<std::size_t>(cap);
    alloc_i(d.atoms.num_bond, c);
    alloc_t(d.atoms.bond_atom, c * MB);
    alloc_i(d.atoms.bond_type, c * MB);
    alloc_i(d.atoms.num_angle, c);
    alloc_t(d.atoms.angle_atom, c * 2 * MA);
    alloc_i(d.atoms.angle_type, c * MA);
    alloc_i(d.atoms.num_dihedral, c);
    alloc_t(d.atoms.dihedral_atom, c * 3 * MD);
    alloc_i(d.atoms.dihedral_type, c * MD);
    // to_cuda already uploaded these for the single-GPU path. Free first so
    // a subdomain rematerialize does not leak that allocation.
    cudaFree(d.atoms.nspecial);
    d.atoms.nspecial = nullptr;
    cudaFree(d.atoms.special);
    d.atoms.special = nullptr;
    alloc_i(d.atoms.nspecial, c * 3);
    alloc_t(d.atoms.special, c * MS);
    if (n <= 0 || !src.has_bonded())
        return;
    // The source per-atom columns are row-major [nlocal, cols]; copy the owned
    // rows into the device array's leading [0, n) rows (same column count, so
    // each is one contiguous block). For a bonded-free frame the topology
    // columns do not exist and the device arrays stay allocated-and-zeroed
    // (num_*=0), so the GPU never reads them — handled by the guard above.
    const auto un = static_cast<std::size_t>(n);
    auto h2d_i = [](int* dst, const int* s, std::size_t cnt) {
        ATV_CUDA_CHECK(cudaMemcpy(dst, s, cnt * sizeof(int), cudaMemcpyHostToDevice));
    };
    auto h2d_t = [](std::int64_t* dst, const TagInt* s, std::size_t cnt) {
        if (cnt)
            copy_h2d(dst, s, cnt);
    };
    h2d_i(d.atoms.num_bond, src.span(kAtom_num_bond).data(), un);
    h2d_i(d.atoms.num_angle, src.span(kAtom_num_angle).data(), un);
    h2d_i(d.atoms.num_dihedral, src.span(kAtom_num_dihedral).data(), un);
    h2d_i(d.atoms.nspecial, src.span(kAtom_nspecial).data(), un * 3);
    h2d_t(d.atoms.bond_atom, src.span(kAtom_bond_atom).data(), un * MB);
    h2d_i(d.atoms.bond_type, src.span(kAtom_bond_type).data(), un * MB);
    h2d_t(d.atoms.angle_atom, src.span(kAtom_angle_atom).data(), un * 2 * MA);
    h2d_i(d.atoms.angle_type, src.span(kAtom_angle_type).data(), un * MA);
    h2d_t(d.atoms.dihedral_atom, src.span(kAtom_dihedral_atom).data(), un * 3 * MD);
    h2d_i(d.atoms.dihedral_type, src.span(kAtom_dihedral_type).data(), un * MD);
    h2d_t(d.atoms.special, src.span(kAtom_special).data(), un * MS);
}

void destroy(Frame& frame)
{
    cudaFree(frame.atoms.x);
    cudaFree(frame.atoms.y);
    cudaFree(frame.atoms.z);
    cudaFree(frame.atoms.x_corr);
    cudaFree(frame.atoms.y_corr);
    cudaFree(frame.atoms.z_corr);
    cudaFree(frame.atoms.vx);
    cudaFree(frame.atoms.vy);
    cudaFree(frame.atoms.vz);
    cudaFree(frame.atoms.fx); // fy, fz live in the same block
    cudaFree(frame.atoms.mass);
    cudaFree(frame.atoms.charge);
    cudaFree(frame.atoms.type);
    cudaFree(frame.atoms.atomic_number);
    cudaFree(frame.atoms.tag);
    cudaFree(frame.atoms.image);
    cudaFree(frame.atoms.d_size);
    cudaFree(frame.scalars);
    cudaFree(frame.force_fault);
    cudaFree(frame.box);

    cudaFree(frame.bonds.atomi);
    cudaFree(frame.bonds.atomj);
    cudaFree(frame.bonds.type);
    cudaFree(frame.bonds.n_bonds);

    cudaFree(frame.angles.atomi);
    cudaFree(frame.angles.atomj);
    cudaFree(frame.angles.atomk);
    cudaFree(frame.angles.type);
    cudaFree(frame.angles.n_angles);

    cudaFree(frame.dihedrals.atomi);
    cudaFree(frame.dihedrals.atomj);
    cudaFree(frame.dihedrals.atomk);
    cudaFree(frame.dihedrals.atoml);
    cudaFree(frame.dihedrals.type);
    cudaFree(frame.dihedrals.n_dihedrals);

    cudaFree(frame.impropers.atomi);
    cudaFree(frame.impropers.atomj);
    cudaFree(frame.impropers.atomk);
    cudaFree(frame.impropers.atoml);
    cudaFree(frame.impropers.type);
    cudaFree(frame.impropers.n_impropers);

    // Multi-GPU per-atom bonded SoA (null on single-GPU frames; cudaFree(0) ok).
    cudaFree(frame.atoms.num_bond);
    cudaFree(frame.atoms.bond_atom);
    cudaFree(frame.atoms.bond_type);
    cudaFree(frame.atoms.num_angle);
    cudaFree(frame.atoms.angle_atom);
    cudaFree(frame.atoms.angle_type);
    cudaFree(frame.atoms.num_dihedral);
    cudaFree(frame.atoms.dihedral_atom);
    cudaFree(frame.atoms.dihedral_type);
    cudaFree(frame.atoms.nspecial);
    cudaFree(frame.atoms.special);

    frame = {};
}

} // namespace cuda
} // namespace ATV
