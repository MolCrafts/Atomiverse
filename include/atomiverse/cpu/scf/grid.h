/// @file cpu/scf/grid.h
/// @brief Molecular integration grid for DFT: Lebedev angular + radial + Becke partitioning.
///
/// Atom-centered quadrature grids for numerical XC integration.
///
/// References:
///   - Lebedev-Laikov: Doklady Math. 59, 477 (1999)
///   - Mura-Knowles radial: JCP 104, 9848 (1996)
///   - Becke partitioning: JCP 88, 2547 (1988)
#pragma once

#include "atomiverse/cpu/scf/native_integrals.h"
#include <vector>

namespace ATV::cpu::scf
{

/// @brief Single quadrature grid point with position and weight.
struct GridPoint
{
    double x{}, y{}, z{}; ///< Position in Bohr.
    double weight{};      ///< Quadrature weight (includes radial, angular, and Becke partition).
    int parent_atom{};    ///< Index of the atom this point is centered on (the
                          ///< atom whose atomic quadrature generated it). The
                          ///< point rides rigidly with this atom; needed by the
                          ///< XC grid-response nuclear gradient.
    double volume = 0.0;  ///< Signed radial/angular volume before Becke partition (Bohr^3).
};

/// @brief A single radial quadrature point.
struct RadialPoint
{
    double r; ///< Radius in Bohr.
    double w; ///< Quadrature weight, includes r^2 Jacobian (so integrals
              ///< of f(r) over 3-space are sum_i w_i * f(r_i) * 4*pi).
};

/// @brief Named DFT integration-grid quality level.
///
/// Selects the radial scheme, the angular Lebedev order set, and the
/// pruning policy for atom-centered DFT quadrature grids.
/// - `SG0`:        uniform-order grid (`n_radial` and `n_angular` taken as given,
///                 Treutler-Ahlrichs radial, no per-shell angular pruning).
///   - `SG1`:        Gill-Johnson-Pople SG-1 standard grid
///                   (Chem. Phys. Lett. 209, 506 (1993)) -- Euler-Maclaurin
///                   radial (50 points), 5-region Lebedev pruning with
///                   orders {6, 38, 86, 194, 86}, Becke size-adjusted
///                   atomic radii. Design accuracy ~0.2 kcal/mol.
///   - `Fine`: high-accuracy grid: Treutler-Ahlrichs M4 radial with
///                   per-element (n_rad) counts and angular pruning in five
///                   radial regions, bounded by a per-period maximum order (302
///                   for Z <= 10, 434 for Z > 10).
enum class GridLevel
{
    SG0,
    SG1,
    Fine
};

/// @brief Molecular integration grid: atom-centered DFT quadrature points.
struct MolecularGrid
{
    std::vector<GridPoint> points; ///< Points with abs(weight)>1e-30, including signed weights.
    int n_radial = 0;              ///< Radial points per atom.
    int n_angular = 0;             ///< Lebedev points per shell for an unpruned grid.

    /// @brief Empty grid (no points); populated later by copy/move
    ///        assignment (e.g. a supplied fixed grid or a level-built one).
    MolecularGrid() = default;

    /// @brief Build atom-centered molecular grid at a named quality level.
    ///
    /// Level-aware grid builder: selects the radial scheme and the
    /// per-radial-shell angular Lebedev order from `level` (see
    /// ::GridLevel). For `GridLevel::SG0` uses the supplied `radial_points` /
    /// `angular_points`. For `SG1` / `Fine` these
    /// arguments are ignored in favour of the level's own constants.
    ///
    /// @param atoms Array of atom descriptors (Z, position in Bohr).
    /// @param natm  Number of atoms.
    /// @param level Named grid quality level.
    /// @param radial_points Radial point count (only used for `GridLevel::SG0`).
    /// @param angular_points Lebedev points per SG0 shell. Supported counts are
    ///        6, 38, 50, 86, 110, 194, 266, 302, 350, 434, 590, 770 and 1454.
    /// @throws std::invalid_argument for an unsupported SG0 point count.
    MolecularGrid(const native::Atom* atoms, int natm, GridLevel level, int radial_points = 50,
                  int angular_points = 110);
};

/// @brief Lebedev angular order to use at a single radial shell.
///
/// Implements the per-shell angular pruning for::GridLevel::SG1 (the 5-region
/// alpha-quadruple table of Gill-Johnson-Pople) and
/// ::GridLevel::Fine (angular pruning bounded by the per-element maximum
/// order). For::GridLevel::SG0 it always returns the uniform order requested by
/// the caller.
///
/// @param level        Named grid quality level.
/// @param Z            Atomic number of the shell's parent atom.
/// @param r            Radius of the current radial shell in Bohr.
/// @param R            Atom-size-adjusted radius in Bohr (Becke convention).
/// @param radial_index Zero-based index of the radial shell.
/// @param n_radial     Total number of radial shells for this atom.
/// @param uniform_order Angular order to return for ::GridLevel::SG0.
/// @return Lebedev point count after pruning, or the supplied uniform count for SG0.
int lebedev_order_for_shell(GridLevel level, int Z, double r, double R, int radial_index, int n_radial,
                            int uniform_order);

/// @brief Euler-Maclaurin radial quadrature for the SG-1 parent grid.
///
/// Implements the Euler-Maclaurin radial mapping used by the SG-1 standard
/// grid (Gill, Johnson, Pople, Chem. Phys. Lett. 209, 506 (1993)):
///   r_i = R * i^2 / (n + 1 - i)^2,   i = 1..n
/// with the matching quadrature weight including the r^2 Jacobian, so the
/// 3-space integral of f(r) is sum_i w_i * f(r_i) after multiplication by
/// the angular weight times 4*pi.
///
/// @param n Number of radial points.
/// @param R Atom-size-adjusted radius in Bohr.
/// @return Vector of n radial points and weights.
std::vector<RadialPoint> radial_grid_euler_maclaurin(int n, double R);

/// @brief Bragg-Slater atomic radius for element Z, in Bohr.
///
/// Throws std::invalid_argument for Z outside the supported range [1, 103].
/// Values are Slater 1964 (JCP 41, 3199) with noble-gas radii from
/// Clementi-Raimondi-Reinhardt 1967 (JCP 47, 1300) and At from Cordero 2008. Period seven uses extended Bragg radii.
///
/// @param Z Atomic number (1 <= Z <= 103).
/// @return Bragg-Slater radius in Bohr.
double bragg_slater_radius(int Z);

} // namespace ATV::cpu::scf
