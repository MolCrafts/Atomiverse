/// @file cpu/scf/internal/eom_sf_ccsd_pack.h
/// @brief Private pack-based EOM-SF-CCSD entry.
#pragma once

#include "atomiverse/cpu/scf/eom_sf_ccsd.h"
#include "atomiverse/cpu/scf/internal/ccsd_pack.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Unrestricted EOM-SF-CCSD excitation energies.
///
/// Builds EOM-EE intermediates
/// (same Gauss–Stanton / Wang–Tu–Wang σ equations as EOM-EE-CCSD), diagonalizes
/// the non-symmetric Jacobian, and returns the lowest spin-flip roots
/// (R1 dominated by α→β when n_α ≥ n_β, else β→α).
///
/// @param sol Converged unrestricted spin-orbital amplitudes and integrals.
/// @param n_states Number of lowest SF roots (dimensionless, ≥ 1).
/// @return SF excitation energies [eV] plus UCCSD energetics [Hartree].
/// @throws std::invalid_argument for an empty space or invalid root count.
EOMSFCCSDResult eom_sf_ccsd_energies(const CCSDSolution& sol, int n_states);

} // namespace scf
} // namespace cpu
} // namespace ATV
