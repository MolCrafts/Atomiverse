/// @file cpu/scf/internal/casci_pack.h
/// @brief Private pack-based CASCI entry (active-space FCI on frozen core).
#pragma once

#include <functional>
#include <variant>

#include "atomiverse/cpu/scf/casci.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

namespace internal
{
class ExactJK;
using CasciSource = std::variant<const ExactJK*, std::reference_wrapper<const RealMatrix>>;
} // namespace internal

/// @brief Fixed-orbital CASCI roots (dense active-space CI).
///
/// Active orbitals are the contiguous block
/// `[ncore, ncore+ncas)` with `ncore = n_occ − nelecas/2` (doubly occupied
/// core below the active window; virtuals above are discarded).
///
/// @param ints     Working-basis one-electron and optional exact integrals.
/// @param det      Converged closed-shell reference determinant.
/// @param e_scf_ha Converged SCF total energy [Hartree] (for `e_corr`).
/// @param ncas     Number of active spatial orbitals (dimensionless).
/// @param nelecas  Number of active electrons (even; closed-shell).
/// @param source Borrowed fitted AO pairs or exact cache (null for dense ERIs).
/// @param n_states Number of lowest roots in the spin-balanced sector.
/// @return CASCI total / correlation energies [Hartree].
/// @throws std::invalid_argument on open-shell, missing ERI, or invalid
///         active-space dimensions (no silent fallback).
CASCIResult casci_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha, int ncas,
                         int nelecas, internal::CasciSource source = nullptr, int n_states = 1);

} // namespace ATV::cpu::scf
