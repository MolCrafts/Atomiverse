/// @file cpu/planewave/internal/periodic_d2.h
/// @brief Periodic Grimme D2 on the host: per-species pair parameters and the
///        energy/force/virial lattice sum (QE 7.6 `mm_dispersion.f90`).
#pragma once

#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/core/planewave/internal/d2.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

namespace ATV::cpu::pw::internal {

/// @brief Species of a frame and the D2 parameters of every species pair.
struct D2Species {
    /// @brief Pair parameters for the atomic numbers present in `frame`.
    /// @param frame Atoms with `kAtom_atomic_number`.
    /// @param model Scale and per-element replacements of the Grimme table.
    /// @throws std::invalid_argument for an atomic number with neither a
    ///         replacement in `model.elements` nor a tabulated value.
    D2Species(const Frame& frame, const ATV::pw::D2& model);
    std::vector<int> species; ///< Species index of each atom.
    int count = 0;            ///< Number of distinct species.
    /// @brief Ordered pair parameters, `pairs[left * count + right]`:
    ///        s6 √(C6_i C6_j) [Ha Bohr⁶] and R0_i + R0_j [Bohr].
    std::vector<ATV::pw::internal::d2::D2Pair> pairs;
};

/// @brief Periodic D2 energy, forces and virial of `frame`.
///
/// Every pair and periodic image within `model.cutoff_bohr` (QE
/// `energy_london`, `force_london`, `stres_london`). Each pair i < j is one
/// translation orbit over all images; a self pair uses the positive half of
/// its images, which equals QE's ½ Σ_ij over the full sum.
/// @param frame Atoms [Å], atomic numbers and the periodic cell.
/// @param model Scale, cutoff and per-element parameters.
/// @return The term in atomic units, forces for every local atom.
/// @throws std::invalid_argument for coincident atoms or unsupported
///         species; as `DispersionGeometry`.
DispersionTerm periodic_d2(const Frame& frame, const ATV::pw::D2& model);

} // namespace ATV::cpu::pw::internal
