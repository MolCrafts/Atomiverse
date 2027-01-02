/// @file cpu/record/cube.h
/// @brief Gaussian ".cube" volumetric file I/O helpers.
///
/// Shared by `DensityCubeWriter` and `OrbitalCubeWriter`. The cube format is
/// fixed: all coordinates are written in Bohr (the SCF convention), values
/// are printed 6 per line in exponential form.
///
/// Specification: http://paulbourke.net/dataformats/cube/
#pragma once

#include <array>
#include <string>
#include <vector>

#include "atomiverse/cpu/scf/native_integrals.h"

namespace ATV::cpu
{
class Frame;
struct DensityGrid;
namespace recorder
{

/// @brief Uniform Cartesian grid in Bohr (cube-file native units).
struct CubeGrid
{
    std::array<double, 3> origin;  ///< Grid origin [Bohr].
    std::array<int, 3> dims;       ///< Number of samples along x,y,z.
    std::array<double, 3> spacing; ///< Sample spacing [Bohr] along each axis.

    /// @brief Grid voxel volume [Bohr^3].
    [[nodiscard]] double voxel() const { return spacing[0] * spacing[1] * spacing[2]; }

    /// @brief Total number of samples.
    /// @throws std::invalid_argument if a dimension is nonpositive or the
    ///         count exceeds the range of long or the sample vector.
    [[nodiscard]] long n_points() const;
};

/// @brief Build a uniform grid that wraps the molecule with a padding margin.
///
/// @param shells  Basis shells (centers already in Bohr).
/// @param padding Extra margin around the shell-center bounding box [Bohr].
/// @param spacing Sample spacing [Bohr] (isotropic for all three axes).
/// @return CubeGrid centered on the bounding box.
/// @throws std::invalid_argument for nonfinite bounds, nonpositive or
///         nonfinite spacing, or dimensions too large to sample.
CubeGrid bounding_box_grid(const std::vector<scf::native::Shell>& shells, double padding = 4.0, double spacing = 0.25);

/// @brief Write a Gaussian cube file.
///
/// Atom block positions and nuclear charges come from `frame` (Å → Bohr).
///
/// @param filename Output path.
/// @param title1   First title line.
/// @param title2   Second title line.
/// @param frame    Geometry (Å) + Z in the atomic_number column.
/// @param grid     Grid description (all Bohr).
/// @param values   Grid values in row-major order (ix, iy, iz) with
///                 iz the fastest axis -- cube-file convention.
/// @throws std::invalid_argument for invalid dimensions, nonfinite coordinates,
///         nonpositive or nonfinite spacing, a value-count mismatch or
///         nonfinite values, before opening the destination.
/// @throws std::runtime_error if the file cannot be opened or a write or
///         the final close fails.
void write_cube(const std::string& filename, const std::string& title1, const std::string& title2, const Frame& frame,
                const CubeGrid& grid, const std::vector<double>& values);

/// @brief Write an evaluated `DensityGrid` as a Gaussian cube file without
///        moving its samples.
///
/// `eval_density_grid` samples the half-open box [origin, origin + extent)
/// with `extent / N` spacing per axis; the cube header reproduces exactly
/// those sample locations (Angstrom -> Bohr).
///
/// @param filename Output path.
/// @param title1   First title line.
/// @param title2   Second title line.
/// @param frame    Nuclear geometry + Z in the atomic_number column (units
///                 resolved as in the CubeGrid overload).
/// @param density  Density grid: Angstrom origin/extents, e/Bohr^3 values.
/// @throws std::invalid_argument for non-positive dimensions, non-finite or
///         non-positive extents, a value-count mismatch or a non-finite
///         value (checked before the file is created).
/// @throws std::runtime_error as the CubeGrid overload.
void write_cube(const std::string& filename, const std::string& title1, const std::string& title2, const Frame& frame,
                const DensityGrid& density);

} // namespace recorder
} // namespace ATV::cpu
