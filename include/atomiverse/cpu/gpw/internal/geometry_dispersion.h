/// @file cpu/gpw/internal/geometry_dispersion.h
/// @brief The dispersion terms that depend on the atoms alone, or on them and
///        the atomic volumes of a density: D3, D4, TS, XDM and MBD.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/core/gpw/dispersion.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

namespace ATV::cpu::gpw::internal
{

/// @brief The nonlocal correlation functional, if @p dispersion is one.
[[nodiscard]] std::optional<ATV::gpw::NonlocalCorrelation> nonlocal_correlation(const ATV::gpw::Dispersion& dispersion);

/// @brief Whether the term scales free-atom parameters by Hirshfeld volumes.
[[nodiscard]] bool needs_volumes(const ATV::gpw::Dispersion& dispersion);

/// @brief Refuse forces and stress of a term that follows the density volumes:
///        the ratios move with the atoms, and that response is missing.
/// @throws std::invalid_argument when `needs_volumes(dispersion)`.
void require_fixed_volumes(const ATV::gpw::Dispersion& dispersion);

/// @brief Dispersion energy [Hartree] of the atoms.
/// @param atoms Positions [Bohr] and atomic numbers.
/// @param cell Orthorhombic edges [Bohr].
/// @param periodic Sum over images.
/// @param dispersion Any term; D2 and nonlocal correlation, which other code
///        evaluates, give zero.
/// @param volume_ratios Effective over free volume of each atom for TS and
///        MBD; empty for free atoms.
/// @throws std::invalid_argument for an element without D3 parameters.
[[nodiscard]] double geometry_dispersion_energy(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell,
                                                bool periodic, const ATV::gpw::Dispersion& dispersion,
                                                const std::vector<double>& volume_ratios = {});

/// @brief Add the forces of `geometry_dispersion_energy` with free-atom
///        volumes to @p forces [Hartree/Bohr].
void add_geometry_dispersion_forces(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell, bool periodic,
                                    const ATV::gpw::Dispersion& dispersion, std::span<std::array<double, 3>> forces);

/// @brief TS or MBD energy [Hartree] with the volumes of a density.
/// @param grid Density grid; its edges are the cell.
/// @param rho Valence density on @p grid [e/Bohr³].
/// @param[out] volume_ratios Hirshfeld over free volume of each atom.
[[nodiscard]] double hirshfeld_dispersion_energy(const UniformGrid& grid, const std::vector<double>& rho,
                                                 const std::vector<GpwAtom>& atoms, bool periodic,
                                                 const ATV::gpw::Dispersion& dispersion,
                                                 std::vector<double>& volume_ratios);

} // namespace ATV::cpu::gpw::internal
