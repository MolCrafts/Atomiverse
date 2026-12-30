/// @file cpu/gpw/internal/poisson_fft.h
/// @brief FFT-based periodic Poisson solver on the GPW uniform grid.
///
/// Solves ∇²V = -4π ρ for the periodic Hartree potential (Hartree atomic units)
/// by transforming the collocated density to reciprocal space, applying
/// V(G) = 4π ρ(G)/|G|² (with the G=0 component set to zero — the usual neutral-
/// background convention for a periodic cell), and transforming back. This is
/// the Hartree step of the GPW chain, sitting on top of the
/// `collocate.h` density grid.
///
/// Periodic only; `mt_poisson.h` solves the isolated problem.
#pragma once

#include <vector>

#include "atomiverse/cpu/gpw/internal/collocate.h"

namespace ATV::cpu::gpw
{

/// @brief Result of the periodic Poisson solve.
struct PoissonResult
{
    std::vector<double> v_r; ///< Hartree potential V(r) on the grid [Hartree].
    double e_hartree = 0.0;  ///< Hartree energy 0.5 ∫ ρ V dr [Hartree].
};

/// @brief Solve the periodic Poisson equation for the Hartree potential.
/// @param grid  Uniform orthorhombic grid.
/// @param rho_r Electron density on the grid, length grid.npts().
/// @param potential Reusable storage for the potential.
/// @return Hartree potential on the grid and the Hartree energy 0.5 Σ_g w ρ_g V_g.
PoissonResult solve_poisson(const UniformGrid& grid, const std::vector<double>& rho_r,
                            std::vector<double> potential = {});

} // namespace ATV::cpu::gpw
