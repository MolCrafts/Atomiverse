/// @file cpu/scf/internal/eom_cc2_pack.h
/// @brief Private pack-based EOM-CC2 entry.
#pragma once

#include "atomiverse/cpu/scf/eom_cc2.h"
#include "atomiverse/cpu/scf/internal/ccsd_pack.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Closed-shell EOM-CC2 singlet excitation energies.
///
/// The EOM-EE-CCSD Jacobian on converged CC2 amplitudes; returns its lowest
/// singlet roots.
///
/// @param sol Converged closed-shell CC2 amplitudes and integrals.
/// @param n_states Number of lowest singlet roots (dimensionless, ≥ 1).
/// @return Singlet ω [eV] plus CC2 energetics.
/// @throws std::invalid_argument for an empty space or invalid root count.
EOMCC2Result eom_cc2_energies(const CCSDSolution& sol, int n_states);

} // namespace scf
} // namespace cpu
} // namespace ATV
