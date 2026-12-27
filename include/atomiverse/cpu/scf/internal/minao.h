/// @file cpu/scf/internal/minao.h
/// @brief MINAO initial-density projector for PySCF-compatible SCF guess.
///
/// Mirrors `pyscf.scf.hf.init_guess_by_minao`: projects atomic fragment
/// densities given in an ANO-derived minimal basis onto the target AO basis
/// via cross-overlap integrals. The direct solve assumes full target rank.
/// Real centers H through Cl have data. Ghosts contribute target AOs only.
/// Callers select Hcore for unsupported packs.
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Check for an all-electron pack with data for each real atom.
/// @param integrals Target basis and atomic centers.
/// @param missing_z Optional output for the first missing atomic number,
///        or zero if no element caused the fallback.
/// @param allow_spherical Enable spherical projection for full-rank UHF and KS guesses.
/// @return Whether the MINAO projector supports this pack.
bool minao_supported(const internal::IntegralView& integrals,
                     int* missing_z = nullptr, bool allow_spherical = false);

/// @brief Build the RHF-style MINAO initial density matrix.
///
/// Returns a symmetric [n_basis x n_basis] density in the target AO basis.
/// Projection can lose norm. Tr(P S) is not rescaled to either the neutral
/// atomic occupation sum or the molecular electron count.
///
/// @param integrals Target-basis integral pack (provides S and atoms).
/// @return Density matrix P in the target AO basis (column-major).
RealMatrix build_minao_density(const internal::IntegralView& integrals);

} // namespace scf
} // namespace cpu
} // namespace ATV
