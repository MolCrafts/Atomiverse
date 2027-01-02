/// @file cpu/observe/density.h
/// @brief Electron density grid evaluation on the CPU (STO-3G basis).
///
/// Called by `cuda::DensityRecorder`, which copies the density matrix P to the host. Basis functions
/// come from the STO-3G table (`scf/basis_data/sto3g.h`) through `scf::ShellList` and
/// `scf::eval_basis` (`scf/basis_eval.h`), as in the cube writers. Compiled only with `ATV_BUILD_HF`
/// (`ATV_HAS_HF`).
///
/// P is not a `cpu::Frame` column, so there is no asynchronous CPU recorder for it.
/// @see cuda::DensityRecorder (cuda/record/density_recorder.cuh)
#pragma once

#include <vector>

namespace ATV::cpu
{

// -- Result type ---------------------------------------------------------------

/// @brief Uniform real-space grid of electron density rho(r).
///
/// The grid is axis-aligned and non-periodic.
/// Indexing: rho[ix * ny * nz + iy * nz + iz]  (C order).
struct DensityGrid
{
    int nx = 0, ny = 0, nz = 0;    ///< Grid dimensions.
    double ox = 0, oy = 0, oz = 0; ///< Grid origin [Angstrom].
    double lx = 0, ly = 0, lz = 0; ///< Box extent [Angstrom].
    std::vector<double> rho;       ///< Density values [nx*ny*nz, e/Bohr^3].

    [[nodiscard]] bool empty() const { return rho.empty(); }
};

// -- Free function -------------------------------------------------------------

/// @brief Evaluate SCF electron density on a uniform grid (canonical STO-3G).
///
/// rho(r) = sum_{mu,nu} P_{mu,nu} phi_mu(r) phi_nu(r)
///
/// The grid bounds are determined from atom positions +/- padding.
/// Element coverage follows the canonical STO-3G table
/// (`scf/basis_data/sto3g.h`).
///
/// @param type_id   Atomic numbers [n_atoms].
/// @param x         Atom x positions [n_atoms, Angstrom].
/// @param y         Atom y positions [n_atoms, Angstrom].
/// @param z         Atom z positions [n_atoms, Angstrom].
/// @param P         Density matrix [n_basis * n_basis], row-major (P is symmetric).
/// @param n_basis   Number of STO-3G basis functions (Cartesian AOs).
/// @param nx        Grid points along x.
/// @param ny        Grid points along y.
/// @param nz        Grid points along z.
/// @param padding   Extra padding around atom bounds [Angstrom].
/// @return Populated DensityGrid (rho in e/Bohr^3).
/// @throws std::runtime_error / std::invalid_argument for an element without
///         STO-3G data, an `n_basis` that is not the STO-3G AO count of the
///         geometry, invalid sizes, null P, or nonfinite coordinates,
///         padding or density samples.
DensityGrid eval_density_grid(const std::vector<int>& type_id, const std::vector<double>& x,
                              const std::vector<double>& y, const std::vector<double>& z, const double* P, int n_basis,
                              int nx, int ny, int nz, double padding);

} // namespace ATV::cpu
