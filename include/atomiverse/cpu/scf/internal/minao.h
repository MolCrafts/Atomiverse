/// @file cpu/scf/internal/minao.h
/// @brief MINAO initial-density projector for the SCF guess.
///
/// Projects atomic fragment densities given in an ANO-derived minimal basis
/// onto the target AO basis via cross-overlap integrals. The direct solve
/// assumes full target rank. Real centers H through Cl have data. Ghosts
/// contribute target AOs only.
#pragma once

#include <string>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace ATV::cpu::scf
{

/// @brief Why the MINAO projector cannot start from this pack.
/// @param integrals Target basis and atomic centers.
/// @param allow_spherical Enable spherical projection for full-rank RHF, UHF and KS guesses.
/// @return The reason, empty for an all-electron pack with data for each real atom.
std::string minao_obstacle(const internal::IntegralView& integrals, bool allow_spherical = false);

/// @brief Build the RHF-style MINAO initial density matrix.
///
/// Returns a symmetric [n_basis x n_basis] density in the target AO basis.
/// Projection can lose norm. Tr(P S) is not rescaled to either the neutral
/// atomic occupation sum or the molecular electron count.
///
/// @param integrals Target-basis integral pack (provides S and atoms).
/// @return Density matrix P in the target AO basis (column-major).
RealMatrix build_minao_density(const internal::IntegralView& integrals);

} // namespace ATV::cpu::scf
