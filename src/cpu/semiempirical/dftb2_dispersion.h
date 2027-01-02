/// @file src/cpu/semiempirical/dftb2_dispersion.h
#pragma once

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{
/// Evaluate the selected molecular D4 term on unwrapped positions.
/// Return energy [eV] and add forces [eV/Å] and stress [eV/Å³] when requested.
double add_d4(const DFTB2& method, const Frame& frame, const PairList* list,
              std::array<std::vector<AccReal>, 3>* forces, std::array<double, 6>* stress);
} // namespace ATV::cpu::semiempirical::internal::dftb2
