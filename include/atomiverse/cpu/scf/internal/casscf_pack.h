/// @file cpu/scf/internal/casscf_pack.h
/// @brief Private pack-based CASSCF entry (active-space FCI + orbital Newton).
#pragma once

#include "atomiverse/cpu/scf/casscf.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Closed-shell CASSCF ground-state energy (dense active-space CI +
///        orbital optimization).
///
/// Integral-level entry for SC-NEVPT2. The product iteration is
/// `CASSCF::run` (`Driver<mc::Phase>`). This function walks the same
/// `CasscfCycle` stages and checks energy, orbital gradient and active density changes.
/// It does not publish `ConvergenceMetrics`.
///
/// Active orbitals are the contiguous block `[ncore, ncore+ncas)` with
/// `ncore = n_occ − nelecas/2`. Non-redundant rotations are core–active,
/// active–virtual, and core–virtual; active–active rotations are redundant for
/// a complete active space and are never stepped.
///
/// @param cycle Caller-owned orbital and CI state retained for PT2.
/// @param energy_tol Maximum change in total energy [Hartree].
/// @param orb_tol Orbital-gradient norm tolerance [Hartree].
/// @param max_macro Maximum (CI + orbital) macro-iterations.
/// @return CASSCF total / correlation energies [Hartree] and bookkeeping.
/// @throws std::invalid_argument on open-shell, missing ERI, or invalid
///         active-space dimensions (no silent fallback).
CASSCFResult casscf_energy(CasscfCycle& cycle, double energy_tol,
                           double orb_tol, int max_macro);

} // namespace scf
} // namespace cpu
} // namespace ATV
