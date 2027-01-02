/// @file src/cpu/semiempirical/dftb2_scc.h
/// @brief Occupations, k points and the converged solution of the DFTB2 charge loop.
#pragma once

#include "dftb2_hamiltonian.h"

#include <array>
#include <vector>

#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Occupied spin orbitals of each channel.
struct Occupancy
{
    int n_alpha = 0;
    int n_beta = 0;
    bool unrestricted = false;
};

/// @throws std::runtime_error when electron count and multiplicity do not fit.
Occupancy resolve_occupancy(double n_elec, int multiplicity);

/// @brief Three parts of the energy.
///
/// Carried out of the launch paths purely so a caller can bisect a residual
/// against the oracle term by term. All [eV].
struct EnergyTerms
{
    double band = 0;      ///< Σ_i n_i ε_i , band energy
    double scc = 0;       ///< ½ Σ γ Δq Δq , SCC energy
    double repulsive = 0; ///< pair repulsive energy
    double exchange = 0;  ///< long-range exchange of LC-DFTB
};

/// Restricted Bloch orbitals from the accepted SCC iterate.
struct BlochOrbitals
{
    std::vector<CplxMatrix> coefficients;
    std::vector<CplxMatrix> overlap;
    std::vector<std::vector<double>> energies_ev;
};

/// Stopping rule and damping of one charge loop.
struct SccLimits
{
    double tol = 0.;
    int max_iter = 0;
    double mix = 0.;
};

/// Where one evaluation leaves its results. Energies in eV, stress in eV/Å³.
struct ScfOutput
{
    std::vector<double>& dq;
    std::vector<double>& spin;
    std::array<double, 6>& stress;
    double& residual;
    int& iterations;
    EnergyTerms& terms;
};

/// Sampling and filling of a closed-shell Bloch ground state.
struct SccResult
{
    std::vector<electronic::KPoint> kpts;
    int n_occ = 0;
};

/// A non-converged SCC is an error, never a silently returned iterate: the
/// undamped Picard loop is a limit cycle, so "last iterate" is selected by the
/// parity of max_iter rather than by physics.
void require_scc_converged(bool converged, double residual, double tol, int max_iter);

} // namespace ATV::cpu::semiempirical::internal::dftb2
