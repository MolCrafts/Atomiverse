/// @file cpu/frame/induced_dipole.h
/// @brief Optional per-atom induced dipoles shared by the solver and Frame exchange.
#pragma once

#include <algorithm>
#include <array>
#include <string_view>

#include "atomiverse/cpu/frame/column.h"

namespace ATV::cpu
{
/// @brief Cartesian induced dipoles in Frame charge times length, in xyz order.
inline constexpr std::array<ColKey<AccReal>, 3> kAtomInducedDipole{{
    {"atoms", "induced_dipole_x", kDynamicFieldId, ColDType::Acc},
    {"atoms", "induced_dipole_y", kDynamicFieldId, ColDType::Acc},
    {"atoms", "induced_dipole_z", kDynamicFieldId, ColDType::Acc},
}};

/// @brief Each component follows the atom through spatial sorting and molpy write-back.
inline constexpr ColumnSpec kInducedDipoleColumn{ColDType::Acc, 1, ColGroup::Core, 0, kColMigrate | kColWriteBack};

namespace internal
{
inline bool is_induced_dipole(std::string_view key)
{
    return std::ranges::find(kAtomInducedDipole, key, &ColKey<AccReal>::key) != kAtomInducedDipole.end();
}
} // namespace internal
} // namespace ATV::cpu
