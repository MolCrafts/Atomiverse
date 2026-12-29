/// @file cpu/gpw/internal/gamma_matrices.h
/// @brief The matrices of a geometry at Γ: overlap, kinetic energy and
///        analytic GTH pseudopotential.
#pragma once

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

/// @brief The overlap alone, equal to the last bit to the one of
///        `gamma_matrices`.
/// @param ao Basis functions with their radii and image counts.
/// @param cell Orthorhombic edges [Bohr].
/// @param periodic Whether the cell repeats.
/// @return S, nb × nb.
linalg::RealMatrix gamma_overlap(const GpwAoBasis& ao, const double cell[3], bool periodic);

} // namespace ATV::cpu::gpw::internal
