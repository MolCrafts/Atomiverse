/// @file cpu/semiempirical/basis_data/alpb.h
/// @brief GFN1 and GFN2 ALPB solvent fits, Ehlert et al., JCTC 17, 4250 (2021).
#pragma once

#include <string_view>

namespace ATV::cpu::semiempirical::basis_data
{
// Columns follow H, C, N, O, P, S, F. Only GFN2 uses the final column.
struct AlpbSolvent
{
    std::string_view name;
    double dielectric, scale, probe_angstrom, shift_kcal_mol;
    double surface[7], screening[7], hydrogen_bond[7];
};
} // namespace ATV::cpu::semiempirical::basis_data
