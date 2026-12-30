/// @file cpu/scf/internal/excited_states_result.h
/// @brief Restricted length-gauge transition properties.
#pragma once

#include "atomiverse/cpu/scf/internal/tdhf_pack.h"

namespace ATV::cpu::scf::internal
{
struct IntegralView;

/// Convert normalized spin-adapted roots to energies [eV], moments [e Bohr] and strengths.
ExcitedStatesResult excited_states_result(const SlaterDeterminant& det, const IntegralView& pack,
                                          const TDHFPack::Roots& roots, ExcitationChannel channel, bool tda_flag);
} // namespace ATV::cpu::scf::internal
