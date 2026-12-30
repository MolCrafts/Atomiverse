/// @file cpu/scf/internal/basis_lookup.h
/// @brief Shared orbital basis and required core potential lookups for host setup.
#pragma once

#include <string_view>
#include <vector>

#include "atomiverse/cpu/scf/basis_set.h"

namespace ATV::cpu::scf::internal
{

/// Unit-norm STO-3G contractions for UHF orbital coefficients on both backends.
const std::vector<basis_data::AtomBasis>& normalized_sto3g();

/// Raw orbital table indexed by elemental Z; unsupported rows are empty.
const std::vector<basis_data::AtomBasis>& basis_table(BasisSet basis);

/// ECP family required by the orbital basis; empty for all-electron defaults.
constexpr std::string_view default_orbital_ecp(BasisSet basis)
{
    if (basis == BasisSet::Def2mTZVP)
        return "def2-ECP+Stuttgart-RSC";
    return (basis == BasisSet::MINIX || basis == BasisSet::Def2MSVP || basis == BasisSet::Def2TZVPPD ||
            basis == BasisSet::Def2TZVPPDCartesian)
               ? "def2-ECP"
               : "";
}

/// A populated ECP row for elemental Z, or nullptr for an all-electron center.
inline const basis_data::AtomEcp* ecp_row(const std::vector<basis_data::AtomEcp>& table, int z)
{
    if (z < 1 || z >= static_cast<int>(table.size()) || table[z].channels.empty())
        return nullptr;
    return &table[z];
}

} // namespace ATV::cpu::scf::internal
