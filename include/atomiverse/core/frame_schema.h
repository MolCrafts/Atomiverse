/// @file core/frame_schema.h
/// @brief Canonical semantic schema for Frame blocks and typed metadata.
///
/// The schema describes meaning and wire identity only: every backend has its own Block/Column
/// representation and resolves these keys at its launch boundary.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "atomiverse/core/precision.h"

namespace ATV
{

/// Runtime dtype of one Block column.  The tag is semantic; the wire schema
/// also fingerprints the configured sizeof(StorageReal/TagInt), so different
/// precision/ID builds cannot accidentally exchange payloads.  `Image` is the
/// per-component periodic image counter `ImageInt` (int32, core/precision.h);
/// it is its own semantic tag even though it shares `int`'s representation.
enum class ColDType : std::uint8_t
{
    Storage,
    Acc,
    Tag,
    Int,
    Image
};

constexpr std::size_t col_dtype_size(ColDType dtype) noexcept
{
    switch (dtype)
    {
    case ColDType::Storage:
        return sizeof(StorageReal);
    case ColDType::Acc:
        return sizeof(AccReal);
    case ColDType::Tag:
        return sizeof(TagInt);
    case ColDType::Int:
        return sizeof(int);
    case ColDType::Image:
        return sizeof(ImageInt);
    }
    return 0;
}

/// Column-width semantics.  Runtime topology strides live in typed Frame
/// metadata and are materialized into concrete Column::cols() values.
enum class ColStride : std::uint8_t
{
    One,
    Fixed3,
    BondPA,
    AnglePA2,
    AnglePA,
    DihedralPA3,
    DihedralPA,
    ImproperPA3,
    ImproperPA,
    MaxSpecial,
};

/// Counted section of an exchange row.
enum class ColGroup : std::uint8_t
{
    Core,
    Bond,
    Angle,
    Dihedral,
    Improper,
    Special
};

inline constexpr unsigned kColNone = 0;
inline constexpr unsigned kColCount = 1u << 0;
inline constexpr unsigned kColTopology = 1u << 1;
inline constexpr unsigned kColIdentityTail = 1u << 2;
/// @brief Declares the write-back set: the columns `to_molpy` returns to
///        the caller's Frame as native f64 (x/y/z, v, f, charge), except
///        one that is still `Block::unset`. Tag and
///        image stay a separate i32 identity path (narrowing + ix/iy/iz split).
inline constexpr unsigned kColWriteBack = 1u << 3;
inline constexpr unsigned kColMigrate = 1u << 4;
// The columns of the comm / border / reverse wires follow from what the mounted components declare
// (`Component::declare_ghosts`, `core/ghost_contract.h`). kColExchange is a flag, because what
// migrates with an atom is a property of the Frame.
inline constexpr unsigned kColExchange = 1u << 5;
inline constexpr unsigned kColState = kColMigrate | kColExchange;
/// @brief This column is a Cartesian coordinate and takes a PBC image
///        shift on the forward/border wires. x/y/z only. Never infer
///        this from `wire_id <= AtomFieldId::z` — a table insert ahead
///        of `z` would then silently add a box length to the new column.
inline constexpr unsigned kColPbcShift = 1u << 6;

/// One canonical field row. `wire_id` is the row index in
/// `ATV_ATOM_FIELDS` (and therefore of `AtomFieldId`). x/y/z are pinned
/// to 0/1/2 by static_assert below so a table reorder fails at compile
/// time rather than silently shifting the wrong column.
struct FieldSpec
{
    std::uint16_t wire_id;
    const char* key;
    ColDType dtype;
    ColStride stride;
    ColGroup group;
    int epi;
    unsigned flags;
};

// id, key, element tier, dtype, stride, group, entries/item, flags
//
// Two per-atom identity columns, one meaning each (an atom type is independent
// of its element):
//   type          -- force-field type index (`kAtom_type`). Keys every
//                    per-type parameter table (typed LJ, Born, DPD, TIP4P,
//                    per-type polarizability, electrode / fix type selectors).
//                    molpy `atoms.type_id`; the type column of `Atoms` in a
//                    LAMMPS data file.
//   atomic_number -- chemical species Z (`kAtom_atomic_number`, 0..118, 0 =
//                    wildcard / no element, e.g. a coarse-grained bead). Keys
//                    every element lookup (basis sets, pseudopotentials,
//                    semiempirical / DFTB parameters, dispersion, masses by
//                    element, element symbols on output). molpy
//                    `atoms.atomic_number`; never guessed from a mass or name.
// Neither column stands in for the other. A source that does not carry one
// leaves it out of the Frame (see `atom_field_how_to`).
#define ATV_ATOM_FIELDS(X)                                                                                             \
    X(x, "x", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack | kColPbcShift)                            \
    X(y, "y", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack | kColPbcShift)                            \
    X(z, "z", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack | kColPbcShift)                            \
    X(vx, "vx", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack)                                         \
    X(vy, "vy", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack)                                         \
    X(vz, "vz", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack)                                         \
    X(fx, "fx", AccReal, Acc, One, Core, 0, kColState | kColWriteBack)                                                 \
    X(fy, "fy", AccReal, Acc, One, Core, 0, kColState | kColWriteBack)                                                 \
    X(fz, "fz", AccReal, Acc, One, Core, 0, kColState | kColWriteBack)                                                 \
    X(mass, "mass", StorageReal, Storage, One, Core, 0, kColState)                                                     \
    X(charge, "charge", StorageReal, Storage, One, Core, 0, kColState | kColWriteBack)                                 \
    X(type, "type", int, Int, One, Core, 0, kColState)                                                                 \
    X(atomic_number, "atomic_number", int, Int, One, Core, 0, kColState)                                               \
    X(tag, "tag", TagInt, Tag, One, Core, 0, kColState | kColIdentityTail)                                             \
    X(image, "image", ImageInt, Image, Fixed3, Core, 0, kColState)                                                     \
    X(num_bond, "num_bond", int, Int, One, Bond, 0, kColState | kColCount)                                             \
    X(bond_atom, "bond_atom", TagInt, Tag, BondPA, Bond, 1, kColState | kColTopology)                                  \
    X(bond_type, "bond_type", int, Int, BondPA, Bond, 1, kColState | kColTopology)                                     \
    X(num_angle, "num_angle", int, Int, One, Angle, 0, kColState | kColCount)                                          \
    X(angle_atom, "angle_atom", TagInt, Tag, AnglePA2, Angle, 2, kColState | kColTopology)                             \
    X(angle_type, "angle_type", int, Int, AnglePA, Angle, 1, kColState | kColTopology)                                 \
    X(num_dihedral, "num_dihedral", int, Int, One, Dihedral, 0, kColState | kColCount)                                 \
    X(dihedral_atom, "dihedral_atom", TagInt, Tag, DihedralPA3, Dihedral, 3, kColState | kColTopology)                 \
    X(dihedral_type, "dihedral_type", int, Int, DihedralPA, Dihedral, 1, kColState | kColTopology)                     \
    X(nspecial, "nspecial", int, Int, Fixed3, Special, 0, kColState | kColCount)                                       \
    X(special, "special", TagInt, Tag, MaxSpecial, Special, 1, kColState | kColTopology)                               \
    X(num_improper, "num_improper", int, Int, One, Improper, 0, kColState | kColCount)                                 \
    X(improper_atom, "improper_atom", TagInt, Tag, ImproperPA3, Improper, 3, kColState | kColTopology)                 \
    X(improper_type, "improper_type", int, Int, ImproperPA, Improper, 1, kColState | kColTopology)

enum class AtomFieldId : std::uint16_t
{
#define ATV_FIELD_ENUM(id, key, Elem, DTag, Stride, Group, epi, flags) id,
    ATV_ATOM_FIELDS(ATV_FIELD_ENUM)
#undef ATV_FIELD_ENUM
    COUNT
};

inline constexpr FieldSpec kAtomFieldSpecs[] = {
#define ATV_FIELD_SPEC(id, key, Elem, DTag, Stride, Group, epi, flags)                                                 \
    FieldSpec{static_cast<std::uint16_t>(AtomFieldId::id),                                                             \
              key,                                                                                                     \
              ColDType::DTag,                                                                                          \
              ColStride::Stride,                                                                                       \
              ColGroup::Group,                                                                                         \
              epi,                                                                                                     \
              flags},
    ATV_ATOM_FIELDS(ATV_FIELD_SPEC)
#undef ATV_FIELD_SPEC
};

inline constexpr int kAtomFieldCount = static_cast<int>(sizeof(kAtomFieldSpecs) / sizeof(FieldSpec));
inline constexpr std::uint16_t kDynamicFieldId = 0xffffu;

static_assert(static_cast<std::uint16_t>(AtomFieldId::x) == 0 && static_cast<std::uint16_t>(AtomFieldId::y) == 1 &&
                  static_cast<std::uint16_t>(AtomFieldId::z) == 2,
              "x/y/z must stay the first three AtomFieldId values so a "
              "PBC-shifted column's wire_id is the axis index; reorder the "
              "table and this assert fails instead of silently shifting a "
              "new column");

/// Compile-time typed column key.  Dynamic columns use kDynamicFieldId and
/// are still dtype-checked by Block::span.
template <typename T>
struct ColKey
{
    const char* block;
    const char* key;
    std::uint16_t wire_id;
    ColDType dtype;
};

#define ATV_FIELD_KEY(id, key, Elem, DTag, Stride, Group, epi, flags)                                                  \
    inline constexpr ColKey<Elem> kAtom_##id{"atoms", key, static_cast<std::uint16_t>(AtomFieldId::id), ColDType::DTag};
ATV_ATOM_FIELDS(ATV_FIELD_KEY)
#undef ATV_FIELD_KEY

/// @brief The how-to for an atoms-Block column a source may leave out.
///
/// `Frame(n)` allocates every schema column. The two identity columns are the
/// exception to "always present": `cpu::from_molpy` and the file readers
/// remove `type` / `atomic_number` when their source does not carry it, so a
/// consumer that needs one reads a missing column — and throws this message —
/// instead of a silent zero (a coarse-grained frame has no species; a QM
/// geometry has no force-field types).
///
/// @param key Column key in the atoms Block.
/// @return The how-to sentence for `type` / `atomic_number`, else nullptr.
constexpr const char* atom_field_how_to(std::string_view key) noexcept
{
    if (key == "type")
    {
        return "the per-atom force-field type index (kAtom_type) is required "
               "here; provide it as molpy atoms.type_id (u64, the same "
               "convention as bonds/angles type_id), the Atoms type column of "
               "a "
               "LAMMPS data file, or write frame.span(kAtom_type) on a C++ "
               "Frame. atomic_number is the chemical species and is not a type";
    }
    if (key == "atomic_number")
    {
        return "the per-atom chemical species Z (kAtom_atomic_number, "
               "0..118) is required here; provide it as molpy "
               "atoms.atomic_number (convert element symbols explicitly with "
               "molpy Element::fill_atomic_numbers) or write "
               "frame.span(kAtom_atomic_number) on a C++ Frame. A force-field "
               "type is not a species";
    }
    return nullptr;
}

/// A typed metadata key.  `serializable` is part of the semantic schema;
/// backend-only entries (population/capacity/index caches) never cross FFI.
template <typename T>
struct MetaKey
{
    const char* key;
    bool serializable;
};

using MetaBool3 = std::array<bool, 3>;
using MetaI32x3 = std::array<std::int32_t, 3>;
using MetaI64x3 = std::array<std::int64_t, 3>;
using MetaU32x3 = std::array<std::uint32_t, 3>;
using MetaU64x3 = std::array<std::uint64_t, 3>;
using MetaF64x3 = std::array<double, 3>;
using MetaF64x6 = std::array<double, 6>;
using MetaF64x9 = std::array<double, 9>;
using MetaReal6 = MetaF64x6;

inline constexpr MetaKey<std::int64_t> kNLocal{"nlocal", false};
inline constexpr MetaKey<std::int64_t> kNGhost{"nghost", false};
inline constexpr MetaKey<std::int64_t> kNMax{"nmax", false};
inline constexpr MetaKey<std::int64_t> kBondPerAtom{"bond_per_atom", false};
inline constexpr MetaKey<std::int64_t> kAnglePerAtom{"angle_per_atom", false};
inline constexpr MetaKey<std::int64_t> kDihedralPerAtom{"dihedral_per_atom", false};
inline constexpr MetaKey<std::int64_t> kImproperPerAtom{"improper_per_atom", false};
inline constexpr MetaKey<std::int64_t> kMaxSpecial{"maxspecial", false};
inline constexpr MetaKey<std::int64_t> kHasBonded{"has_bonded", false};
inline constexpr MetaKey<std::int64_t> kNextTag{"next_tag", false};

inline constexpr MetaKey<std::int64_t> kStep{"step", true};
inline constexpr MetaKey<double> kEnergy{"energy", true};
/// @brief Selected Ewald interaction [run energy], independent of system totals.
inline constexpr MetaKey<double> kEwaldGroupEnergy{"ewald_group_energy", true};
/// @brief Force on group A due to group B [run force], x, y, z.
inline constexpr MetaKey<MetaF64x3> kEwaldGroupForce{"ewald_group_force", true};
/// Molecular dipole moment [run charge × length], written by cpu::MultipoleObserver.
inline constexpr MetaKey<MetaF64x3> kDipole{"dipole", true};
/// Traceless Buckingham quadrupole [run charge × length²], packed xx,xy,xz,yy,yz,zz.
inline constexpr MetaKey<MetaF64x6> kQuadrupole{"quadrupole", true};
/// Multipole expansion origin (center of nuclear charge) [run length].
inline constexpr MetaKey<MetaF64x3> kMultipoleOrigin{"multipole_origin", true};
/// @brief Accepted molecular SCF dipole [e*Angstrom], x,y,z, origin (0,0,0).
/// Written once by a successful mutable RKS/UKS run/forces or nested
/// mount; overwrite even on a mount. Effective ECP charges; no embedding sites.
inline constexpr MetaKey<MetaF64x3> kScfDipole{"scf_dipole", true};
/// @brief Accepted raw SCF second charge moment [e*Angstrom^2], origin zero.
/// Row-major xx,xy,xz,yx,yy,yz,zx,zy,zz. No division by two or traceless
/// transform. Same publication rules as kScfDipole; const run writes neither.
inline constexpr MetaKey<MetaF64x9> kScfQuadrupoleRaw{"scf_quadrupole_raw", true};
inline constexpr MetaKey<double> kEnergyPair{"energy_pair", true};
/// @brief Point-site pair energies in run energy units, ordered LJ, q-q, q-μ and μ-μ.
inline constexpr std::array kPointEnergies = {
    MetaKey<double>{"energy_point_lj", true}, MetaKey<double>{"energy_point_qq", true},
    MetaKey<double>{"energy_point_qmu", true}, MetaKey<double>{"energy_point_mumu", true}};
inline constexpr MetaKey<double> kEnergyBond{"energy_bond", true};
inline constexpr MetaKey<double> kEnergyAngle{"energy_angle", true};
inline constexpr MetaKey<double> kEnergyDihedral{"energy_dihedral", true};
inline constexpr MetaKey<double> kEnergyImproper{"energy_improper", true};
/// Charging-work bookkeeping \(-\sum_i \Psi_i Q_i\) [eV].
inline constexpr MetaKey<double> kEnergyChargingWork{"energy_charging_work", true};
/// @brief Electronic-structure share of `kEnergy` [eV] — an **accumulator**
///        channel, written `+=` by every in-plan electronic-structure source
///        (Gaussian SCF, GPW, plane-wave, AM1/RM1, DFTB2) and cleared by
///        `ZeroEnergy` in lockstep with `kEnergy`.
///
/// Deliberately ONE key shared by every electronic method: co-bound electronic
/// sources legitimately merge into a single "electronic share" (Δ-learning, the
/// QM region of a QM/MM partition), so per-method keys would be key explosion
/// with no consumer. With a sole electronic source it equals `kEnergy`;
/// co-bound with classical terms it is the attributable QM part.
inline constexpr MetaKey<double> kEnergyElectronic{"energy_electronic", true};
inline constexpr MetaKey<double> kKinetic{"kinetic", true};
inline constexpr MetaKey<double> kConserved{"conserved", true};
/// @brief Accumulated heat-bath energy of velocity rescaling,
///        \(\tilde H = -\sum \Delta K\) [run energy units]. Each `Berendsen`, `TempRescale` or `FixCSVR`
///        instance adds its own transfer to this shared term across steps
///        and runs of one Frame. With velocity Verlet,
///        `kConserved = kEnergy + kKinetic + kThermostatEnergy`. In NPH mode
///        the integrator publishes its extended Hamiltonian separately in `kConserved`.
inline constexpr MetaKey<double> kThermostatEnergy{"thermostat_energy", true};
/// Fictitious CP electronic kinetic energy \(T_e\) [eV] (CPMD evaluators;
/// adiabaticity monitor).
inline constexpr MetaKey<double> kEnergyElectronKinetic{"energy_electron_kinetic", true};
/// Nosé–Hoover electronic thermostat energy [eV] (0 for NVE electrons).
inline constexpr MetaKey<double> kEnergyElectronThermostat{"energy_electron_thermostat", true};
/// @brief Configurational stress: the **extensive Voigt virial**
///        \(W_{ab}=\sum_{i<j} r_{ij,a}F_{ij,b}\), Voigt order
///        (xx, yy, zz, xy, xz, yz), in **run energy units**, **compression-positive**,
///        **excluding** the kinetic term (that is `kStressKinetic`).
///
/// Extensive, because every evaluator `+=`-accumulates onto this one key and the driver sums the
/// rank-local partials.
///
/// Consequences for producers and consumers:
/// - Classical pair/bond/long-range writers already accumulate \(W\) directly.
/// - Methods that naturally compute the intensive
///   \(\sigma_{ab}=-(1/\Omega)\,\partial E/\partial\varepsilon_{ab}\)
///   (PW, GPW, DFTB2) multiply by the cell volume **at the Frame write**; their
///   own `last_stress()` / `pw_stress()` returns stay intensive [eV/Å³].
/// - Every consumer divides by \(V\) to obtain a pressure: `IsotropicCellRelax`
///   and `JointIsotropicRelax` use \(\mathrm{tr}(W)/(3V)\),
///   `AnisotropicCellRelax` and `TriclinicCellRelax` use \(W_{ab}/V\), and
///   `StressConverged` compares selected components after conversion to
///   run pressure units. Shear virials appear once, with no factor of two.
///   Applied pressures affect the strain step and verdict only. The Frame
///   retains the internal potential energy and unshifted virial.
///
/// Sign and factor follow Nielsen & Martin, Phys. Rev. B **32**, 3780 (1985),
/// Eqs. (5)–(6) (\(\sigma_{\alpha\beta}=T_{\alpha\beta}/\Omega\)); the DFT
/// strain-derivative form and the classical virial are the *same tensor* up to
/// \(1/\Omega\), since \(\partial E/\partial\varepsilon_{ab}=-W_{ab}\).
inline constexpr MetaKey<MetaF64x6> kStress{"stress", true};
/// @brief Kinetic stress \(\sum_i m_i v_{ia} v_{ib}\) [eV] — extensive, same
///        Voigt order and sign convention as `kStress`, kept on a separate key
///        so a 0 K geometry optimization can ignore it.
inline constexpr MetaKey<MetaF64x6> kStressKinetic{"stress_kinetic", true};
/// Per-electrode total charge [e], first ≤3 electrodes (ElectrodeChargeObserver).
inline constexpr MetaKey<MetaF64x3> kElectrodeCharge{"electrode_charge", true};
/// Differential capacitance \(C_{\mathrm{diff}}=\mathrm{Var}(Q)/(k_B T)\) [e/V]
/// from electrode charge fluctuations (CapacitanceChargeFluctuation).
inline constexpr MetaKey<double> kCapacitanceDiff{"capacitance_diff", true};
/// Integral capacitance \(C_{\mathrm{int}}=\langle Q\rangle/\Delta\Psi\) [e/V]
/// when \(\Delta\Psi\) is supplied (CapacitanceChargeFluctuation).
inline constexpr MetaKey<double> kCapacitanceIntegral{"capacitance_integral", true};
/// Planar slab potential drop \(\Psi(z_{\max})-\Psi(z_{\min})\) [V]
/// (PotentialProfile observer; left-edge gauge \(\Psi(z_{\min})=0\)).
inline constexpr MetaKey<double> kPotentialDrop{"potential_drop", true};

} // namespace ATV
