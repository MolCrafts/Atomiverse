/// @file cpu/scf/eom_ea_ccsd.h
/// @brief EOM-EA-CCSD electron-attachment energies (public API).
///
/// CCSD<RHF> and CCSD<UHF> drive a fresh parent solve followed by
/// EOM-EA on the similarity-transformed
/// Hamiltonian (Nooijen & Bartlett, J. Chem. Phys. **102**, 3629 (1995);
/// Stanton & Bartlett, J. Chem. Phys. **98**, 7029 (1993)).
#pragma once

#include <vector>

namespace ATV::cpu::scf
{

/// @brief EOM-EA-CCSD electron-attachment energies on an RHF or UHF reference.
struct EOMEACCSDResult
{
    /// @brief Attachment energies ω = E(N+1) − E_CCSD(N) [eV], ascending
    ///        with spatial (RHF) or spin-channel (UHF) multiplicities retained.
    std::vector<double> energy_ev;

    /// @brief CCSD correlation energy E_CCSD − E_HF [Hartree].
    double e_corr_ha = 0.0;
    /// @brief CCSD total energy E_HF + E_corr [Hartree].
    double e_ccsd_ha = 0.0;
    /// @brief Jacobi micro-iterations used to converge the CCSD amplitudes.
    int ccsd_iterations = 0;
    /// @brief True when CCSD amplitudes converged and EOM roots were obtained.
    bool converged = false;
    /// @brief Normalized right residuals [Ha].
    std::vector<double> residual_norm_ha;
};

} // namespace ATV::cpu::scf
