/// @file cpu/gpw/internal/scf_paths.h
/// @brief The two self-consistent solvers of `GpwDft`: real matrices at Γ and
///        Bloch matrices on a k-point sampling.
///
/// Both assemble the operators of one geometry, iterate the density and fill a
/// `GpwResult`. `GpwDft` owns the iteration loop and its stopping rule; the
/// solvers hand it the steps through `ScfDrive` and `OtDrive`.
#pragma once

#include <functional>
#include <string>
#include <tuple>
#include <vector>

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Terms that depend on the ions alone.
struct IonicTerms
{
    std::vector<double> density;         ///< Gaussian cores on the grid [e/Bohr³].
    std::vector<double> local_potential; ///< Short-range GTH on the grid [Hartree]; empty when analytic.
    double self_energy = 0.0;            ///< Electrostatic self energy of the cores [Hartree].
    double overlap_energy = 0.0;         ///< Correction for overlapping cores [Hartree].
    double dispersion = 0.0;             ///< Dispersion of the atoms alone [Hartree].
};

/// @brief Steps of one mixing iteration, built around the published values.
using ScfSteps = std::function<std::tuple<KsBuildStage::Op, MixStage::Op, DiagonalizeStage::Op, DensityStage::Op>(
    double& e_total, double& residual, const double& previous_energy)>;

/// @brief Run mixing iterations to convergence; returns whether they converged.
using ScfDrive = std::function<bool(const ScfSteps& steps, GpwResult& result)>;

/// @brief Run orbital-transformation iterations: one measurement and one
///        update each. The update returns true to give up.
using OtDrive =
    std::function<bool(std::function<OtResidual(int)> measure, std::function<bool(int)> update, GpwResult& result)>;

/// @brief Initial guess at Γ. Every pointer may be null.
struct GammaGuess
{
    const linalg::RealMatrix* C = nullptr;
    const linalg::RealMatrix* P = nullptr; ///< Total density, or alpha with two spins.
    const linalg::RealMatrix* P_beta = nullptr;
};

/// @brief Initial Bloch densities, one per k point. Every pointer may be null.
struct BlochGuess
{
    const std::vector<linalg::CplxMatrix>* P = nullptr; ///< Total, or alpha with two spins.
    const std::vector<linalg::CplxMatrix>* P_beta = nullptr;
};

/// @brief Solve at the Γ point.
/// @param geometry Atoms, basis and grids.
/// @param cfg Parameters of the method.
/// @param ions Terms of the ions.
/// @param workspace Receives the converged potentials for the forces.
/// @param guess Initial orbitals or densities.
/// @param max_steps Iteration limit of this solve.
/// @param scf Loop for density mixing.
/// @param ot Loop for the orbital transformation.
/// @return Energies, orbitals and density.
/// @throws std::invalid_argument for a guess that does not fit the method.
/// @throws std::runtime_error when the basis cannot hold the electrons.
GpwResult solve_gamma(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace,
                      const GammaGuess& guess, int max_steps, const ScfDrive& scf, const OtDrive& ot);

/// @brief Solve on a k-point sampling, with one or two spin channels.
///
/// Under initialized MPI the k points are distributed round-robin over
/// `MPI_COMM_WORLD`. Every rank returns the same result.
/// @param geometry Atoms, basis, k points and Bloch tables.
/// @param cfg Parameters of the method.
/// @param ions Terms of the ions.
/// @param workspace Receives the converged potentials and densities for the forces.
/// @param guess Initial densities.
/// @param scf Loop for density mixing.
/// @param ot Loop for the orbital transformation.
/// @return Energies, and orbitals and density per k point.
/// @throws std::invalid_argument for a guess that does not fit the method.
/// @throws std::runtime_error when the basis cannot hold the electrons.
GpwResult solve_kpoints(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace,
                        const BlochGuess& guess, const ScfDrive& scf, const OtDrive& ot);

} // namespace ATV::cpu::gpw::internal
