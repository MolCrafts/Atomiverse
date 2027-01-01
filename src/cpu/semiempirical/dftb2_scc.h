/// @file src/cpu/semiempirical/dftb2_scc.h
/// @brief Occupations, k points and the converged solution of the DFTB2 charge loop.
#pragma once

#include "dftb2_hamiltonian.h"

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
};

/// Restricted Bloch orbitals from the accepted SCC iterate.
struct BlochOrbitals
{
    std::vector<CplxMatrix> coefficients;
    std::vector<CplxMatrix> overlap;
    std::vector<std::vector<double>> energies_ev;
};

/// Converged charges, energies and orbitals or Bloch densities.
struct SccResult
{
    double energy = 0;
    /// Σ_i n_i ε_i [eV], the band energy.
    double e_band = 0;
    /// ½ Σ_AB γ_AB Δq_A Δq_B [eV], the SCC energy.
    double e_scc = 0;
    /// Pair repulsive sum [eV].
    double e_rep = 0;
    double residual = 0;
    int iterations = 0;
    std::vector<double> dq;
    std::vector<double> spin; // m_A = Nα − Nβ
    // Orbitals borrow the owning Workspace until its next solve/rebuild.
    // Restricted-path orbitals for closed-form forces.
    const linalg::RealMatrix* C = nullptr;
    const linalg::RealVector* eps = nullptr;
    int n_occ = 0;
    // Unrestricted-path orbitals (α/β) for collinear open-shell analytic F.
    // At positive temperature the columns include sqrt(occupation),
    // and n_alpha and n_beta count the contributing columns.
    const linalg::RealMatrix* Ca = nullptr;
    const linalg::RealMatrix* Cb = nullptr;
    const linalg::RealVector* eps_a = nullptr;
    const linalg::RealVector* eps_b = nullptr;
    int n_alpha = 0;
    int n_beta = 0;
    bool unrestricted = false;
    // Multi-k path: converged Bloch densities for the analytic gradient.
    // Restricted: P(k) = 2 Σ_o C C†, W(k) = 2 Σ_o ε C C†.
    // Open shell: Pak/Pbk (α/β, occupation 1) and totals Pk=Pa+Pb, Wk=Wa+Wb.
    std::vector<electronic::KPoint> kpts;
    std::vector<CplxMatrix> Pk;
    std::vector<CplxMatrix> Wk;
    std::vector<CplxMatrix> Pak;
    std::vector<CplxMatrix> Pbk;
    std::vector<CplxMatrix> Wak;
    std::vector<CplxMatrix> Wbk;
};

/// A non-converged SCC is an error, never a silently returned iterate: the
/// undamped Picard loop is a limit cycle, so "last iterate" is selected by the
/// parity of max_iter rather than by physics.
void require_scc_converged(bool converged, double residual, double tol, int max_iter);

/// ½ Σ_A W_A m_A² [eV].
double spin_energy(const std::vector<double>& spin_w_ev, const std::vector<double>& mspin);

} // namespace ATV::cpu::semiempirical::internal::dftb2
