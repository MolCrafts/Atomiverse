/// @file cpu/planewave/internal/dispersion_term.h
/// @brief One evaluated dispersion term, its lattice images and species, and
///        its host publication into a PW result, shared by both backends and
///        by every dispersion model.
#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace ATV::cpu::pw::internal {

/// @brief Energy, forces and virial of one dispersion evaluation, in atomic
///        units. Geometry only: it never depends on the density.
struct DispersionTerm {
    double energy_ha = 0; ///< Energy [Ha].
    /// @brief Forces −∂E/∂R_A [Ha/Bohr], one row per local atom.
    std::vector<std::array<double, 3>> forces_ha_bohr;
    /// @brief Virial W = −∂E/∂ε [Ha] in Voigt order (xx, yy, zz, xy, xz, yz);
    ///        the stress is W/Ω.
    std::array<double, 6> virial_ha{};
};

/// @brief Wrapped positions and the lattice translations a dispersion model
///        sums over.
///
/// Fractional positions are wrapped into [0, 1), so every fractional offset
/// between two sites lies in (−1, 1) and the pair grid |n_k| ≤
/// ceil(pair_cutoff / h_k), for face heights h_k, holds every image within
/// the pair cutoff even in a skew cell. The coordination grid, centred on
/// the same origin, holds |n_k| ≤ ceil(coordination_cutoff / h_k). Both are
/// odd, z fastest, so translation zero is the middle entry and the second
/// half is the positive half used for self images.
struct DispersionGeometry {
    /// @brief Image bounds of a periodic frame.
    /// @param frame Atoms [Å] and a cell of positive volume.
    /// @param pair_cutoff_bohr Pair cutoff [Bohr], > 0 (D3: √9000; D2: the
    ///        model's `cutoff_bohr`).
    /// @param coordination_cutoff_bohr Coordination cutoff [Bohr], ≥ 0 (D3:
    ///        40; 0 for a model without coordination numbers, which leaves
    ///        only translation zero in that grid).
    /// @throws std::invalid_argument for a cell without volume or a
    ///         non-positive pair cutoff; std::length_error when the image
    ///         count overflows.
    DispersionGeometry(const Frame& frame, double pair_cutoff_bohr,
                       double coordination_cutoff_bohr);
    std::vector<Vec3> positions;            ///< Wrapped positions [Bohr].
    std::vector<Vec3> shifts;               ///< Pair-grid translations [Bohr].
    std::array<int, 3> pair_extent;         ///< Pair-grid extents.
    std::array<int, 3> coordination_extent; ///< Coordination-grid extents.
    int capacity = 1; ///< Coordination-grid size (product of extents).
};

/// @brief The distinct atomic numbers of a frame and each atom's index into
///        them (first-appearance order).
struct FrameSpecies {
    /// @brief Index the atomic numbers of `frame`.
    /// @param frame Atoms with `kAtom_atomic_number`.
    explicit FrameSpecies(const Frame& frame);
    std::vector<int> species;  ///< Index into `elements` of each atom.
    std::vector<int> elements; ///< Distinct atomic numbers.
};

/// @brief Reject a dispersion model that cannot be evaluated.
/// @param dispersion The method's dispersion term.
/// @param xc The method's exchange–correlation functional.
/// @throws std::invalid_argument when D3 is combined with a functional
///         other than `XCType::PBE` (only the PBE parameters are tabulated),
///         or for a D2 with a negative or non-finite scale, a non-positive
///         cutoff, or an element entry outside Z = 1..86, with C6 < 0 or
///         R0 ≤ 0.
void validate_dispersion(const ATV::pw::Dispersion& dispersion, xc::XCType xc);

/// @brief Add a dispersion energy to an SCF result.
/// @param energy_ha Dispersion energy [Ha].
/// @param result Result whose `energy_ha` and `energy` [Ry] both change.
void add_dispersion_energy(double energy_ha, PWResult& result);

/// @brief Add dispersion forces and stress to host derivative buffers.
/// @param volume_ang3 Cell volume [Å³].
/// @param forces_ha_bohr Row-major forces [Ha/Bohr], three per atom (a
///        `DispersionTerm` passes `forces_ha_bohr.data()->data()`), or null
///        when `forces` is null.
/// @param virial_ha Voigt virial [Ha], or null when `stress` is null.
/// @param forces Forces [eV/Å] to add to (one row per atom), or null.
/// @param stress Voigt stress [eV/Å³] to add to, or null.
void add_dispersion_derivatives(double volume_ang3,
                                const double* forces_ha_bohr,
                                const double* virial_ha,
                                std::vector<std::array<double, 3>>* forces,
                                std::array<double, 6>* stress);

} // namespace ATV::cpu::pw::internal
