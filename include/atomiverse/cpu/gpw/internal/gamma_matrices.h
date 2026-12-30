/// @file cpu/gpw/internal/gamma_matrices.h
/// @brief The matrices of a geometry at Γ: overlap, kinetic energy and
///        analytic GTH pseudopotential.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::gpw::internal
{

/// Images and primitive pairs with a smaller Gaussian product are left out of
/// the analytic matrices. The energy, the forces and the stress use one value.
inline constexpr double kBuildScreen = 1e-12;

/// @brief The Gaussian of a grid primitive, without its coefficient.
inline Prim gaussian_of(const GridPrimitive& p)
{
    return {p.alpha, {p.center[0], p.center[1], p.center[2]}, {p.l[0], p.l[1], p.l[2]}};
}

/// @brief The elements of @p m by rows, as the grid kernels take them.
inline std::vector<double> to_rows(const linalg::RealMatrix& m)
{
    std::vector<double> v;
    v.reserve(m.size());
    for (std::size_t i = 0; i < m.shape(0); ++i)
    {
        for (std::size_t j = 0; j < m.shape(1); ++j)
            v.push_back(m(i, j));
    }
    return v;
}

/// @brief Real matrices summed over the lattice images.
struct GammaMatrices
{
    linalg::RealMatrix S;        ///< Overlap, nb × nb.
    linalg::RealMatrix T;        ///< Kinetic energy [Hartree].
    linalg::RealMatrix V_pseudo; ///< Nonlocal and analytic local GTH [Hartree].
};

/// @brief Build S, T and the pseudopotential matrix.
/// @param ao Basis functions with their radii and image counts.
/// @param atoms Pseudopotential centers.
/// @param cell Orthorhombic edges [Bohr].
/// @param periodic Whether the cell repeats.
/// @param local_on_grid Whether the grid holds the local potential, so that
///        only the nonlocal part enters the matrix.
/// @return All three matrices.
GammaMatrices gamma_matrices(const GpwAoBasis& ao, const std::vector<GpwAtom>& atoms, const double cell[3],
                             bool periodic, bool local_on_grid);

/// @brief Add analytic local forces with the same nearest images and Gaussian screen as the Γ matrix.
/// @param geometry Basis functions, potential centers and cell [Bohr].
/// @param derivatives Center derivatives per basis function and direction.
/// @param radii Support of each derivative [Bohr].
/// @param owner Atom of each basis function.
/// @param images Lattice half-counts covering the derivatives.
/// @param density Spin-summed density matrix.
/// @param forces Forces per atom [Hartree/Bohr].
void add_local_gamma_forces(const GpwGeometry& geometry, std::span<const std::array<GridBasisFunction, 3>> derivatives,
                            std::span<const std::array<double, 3>> radii, std::span<const int> owner,
                            const int images[3], const linalg::RealMatrix& density,
                            std::vector<std::array<double, 3>>& forces);

/// @brief The overlap alone, equal to the last bit to the one of
///        `gamma_matrices`.
/// @param ao Basis functions with their radii and image counts.
/// @param cell Orthorhombic edges [Bohr].
/// @param periodic Whether the cell repeats.
/// @return S, nb × nb.
linalg::RealMatrix gamma_overlap(const GpwAoBasis& ao, const double cell[3], bool periodic);

} // namespace ATV::cpu::gpw::internal
