/// @file cpu/scf/internal/mp4_pack.h
/// @brief Private pack-based MP4(SDTQ) entry (method implementation / unit tests).
#pragma once

#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/mp4.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV::cpu::scf
{

/// @brief Closed-shell canonical MP4(SDTQ) energy from a converged RHF reference.
///
/// For first-order doubles \(t\) and fluctuation potential \(W\),
/// each rank contributes the squared moment \(|(Wt)_I|^2\) divided by
/// the occupied-minus-virtual energy difference \(\Delta_I\).
/// The quadruples channel includes normalization,
/// \(E_Q^{(4)}=\sum_{I\in Q}|(Wt)_I|^2/\Delta_I-E^{(2)}\|t\|^2\).
///
/// Frozen-core: lowest `n_frozen` spatial occupied MOs (both spins) are
/// excluded from the correlated SO set.
///
/// @param ints     Integral pack with the ERI tensor materialized.
/// @param det      Converged closed-shell reference (MO coeffs + energies).
/// @param e_scf_ha Converged SCF total energy [Hartree].
/// @param n_frozen Lowest occupied spatial MOs frozen (0 = full correlation).
/// @return MP4 correlation pieces and total energy [Hartree].
MP4Result mp4_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
                     int n_frozen = 0);

} // namespace ATV::cpu::scf
