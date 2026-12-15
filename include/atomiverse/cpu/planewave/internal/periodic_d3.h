/// @file cpu/planewave/internal/periodic_d3.h
/// @brief Periodic PBE-D3 on the host: lattice images, per-species reference
///        tables and the energy/force/virial evaluation (QE 7.6 dft-d3).
#pragma once

#include <array>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

namespace ATV::cpu::pw::internal {

/// @brief Species of a frame and the reference data of every species pair,
///        condensed from the shared tables (`dispersion::D3Params`).
struct D3Species {
    /// @brief Tables for the atomic numbers present in `frame`.
    /// @param frame Atoms with `kAtom_atomic_number`.
    /// @throws std::invalid_argument for an atomic number without D3 C6
    ///         references (`dispersion::D3Params::supports_element`).
    explicit D3Species(const Frame& frame);
    std::vector<int> species; ///< Species index of each atom.
    int count = 0;            ///< Number of distinct species.
    /// @brief Ordered pair tables, `pairs[left * count + right]`.
    std::vector<ATV::pw::internal::d3::D3Pair> pairs;
};

/// @brief Periodic PBE-D3 energy, forces and virial of `frame`.
///
/// Two-body sum over pairs within √9000 Bohr, coordination numbers and the
/// optional ATM triangles within 40 Bohr, then the C6 chain rule through the
/// coordination numbers (QE `pbcgdisp`). Each pair and each triangle is one
/// translation orbit: the least site sits at translation zero, a self pair
/// uses only the positive half of its images.
/// @param frame Atoms [Å], atomic numbers and the periodic cell.
/// @param model Damping and the three-body switch.
/// @return The term in atomic units, forces for every local atom.
/// @throws std::invalid_argument for coincident atoms or unsupported
///         species; as `DispersionGeometry`.
DispersionTerm periodic_d3(const Frame& frame, const ATV::pw::D3& model);

} // namespace ATV::cpu::pw::internal
