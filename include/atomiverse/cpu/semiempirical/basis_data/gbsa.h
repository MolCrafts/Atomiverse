/// @file cpu/semiempirical/basis_data/gbsa.h
/// @brief Molecular GBSA parameters in the element order of each GFN Hamiltonian.
#pragma once

#include <string_view>

namespace ATV::cpu::semiempirical::basis_data
{
struct GbsaSolvent
{
    std::string_view name;
    double dielectric, scale, probe_angstrom, shift_kcal_mol, offset_tenths_angstrom;
    double surface[7], screening[7], hydrogen_bond[7];
};
} // namespace ATV::cpu::semiempirical::basis_data
