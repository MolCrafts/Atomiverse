/// @file cpu/scf/internal/nevpt2_pack.h
/// @brief Private pack-based SC-NEVPT2 entry (CASSCF + strongly contracted PT2).
#pragma once

#include "atomiverse/cpu/scf/nevpt2.h"

namespace ATV {
namespace cpu {
namespace scf {

struct CasscfCycle;

/// @brief Closed-shell strongly contracted NEVPT2 energy on a CASSCF reference.
///
/// Evaluates the
/// eight SC-NEVPT2 perturber classes (Sr, Si, Sij, Srs, Sir, Sijr, Srsi, Sijrs).
/// When ncore = nvirt = 0 every class contributes identically zero (no external
/// correlation space), matching PySCF `mrpt.NEVPT` on full-valence CAS(2,2)
/// H₂/STO-3G.
///
/// @param cycle Accepted CASSCF state. Expands the ERIs for external orbitals.
/// @return NEVPT2 total / PT2 correlation [Hartree] and bookkeeping.
NEVPT2Result nevpt2_energy(CasscfCycle& cycle);

} // namespace scf
} // namespace cpu
} // namespace ATV
