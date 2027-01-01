#pragma once

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV::cpu::scf::internal
{
/// Molecular D4 with an untruncated EEQ matrix. The full list must
/// span the molecule. Positions are in Bohr, results in atomic units.
D4Result molecular_d4(const std::vector<int>& numbers, const std::vector<std::array<double, 3>>& positions,
                      const PairList& list, const D4Parameters& parameters);
} // namespace ATV::cpu::scf::internal
