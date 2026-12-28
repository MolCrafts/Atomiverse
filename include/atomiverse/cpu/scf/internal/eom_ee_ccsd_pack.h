/// @file cpu/scf/internal/eom_ee_ccsd_pack.h
/// @brief Private pack-based EOM-EE-CCSD entry.
#pragma once

#include "atomiverse/cpu/scf/eom_ee_ccsd.h"
#include "atomiverse/cpu/scf/internal/ccsd_pack.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Closed-shell EOM-EE-CCSD singlet excitation energies.
///
/// Builds EOM-EE intermediates, diagonalizes the non-symmetric Jacobian in the
/// packed singles+doubles space, and returns the lowest singlet roots.
///
/// @param sol Converged closed-shell CCSD amplitudes and integrals.
/// @param n_states Number of lowest singlet roots (dimensionless, ≥ 1).
/// @return Singlet ω [eV] plus CCSD energetics.
/// @throws std::invalid_argument for an empty space or invalid root count.
EOMEECCSDResult eom_ee_ccsd_energies(const CCSDSolution& sol, int n_states);

} // namespace scf
} // namespace cpu
} // namespace ATV
