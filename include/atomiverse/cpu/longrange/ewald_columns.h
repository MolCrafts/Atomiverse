#pragma once

#include <algorithm>
#include <array>
#include <string_view>

#include "atomiverse/cpu/frame/column.h"

namespace ATV::cpu
{
/// @brief Site energy (including self and background) and raw reciprocal virial, in run energy units.
inline constexpr std::array<ColKey<AccReal>, 7> kAtomEwald{{
    {"atoms", "ewald_energy", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_xx", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_yy", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_zz", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_xy", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_xz", kDynamicFieldId, ColDType::Acc},
    {"atoms", "ewald_virial_yz", kDynamicFieldId, ColDType::Acc},
}};

/// @brief Scalar results follow the atom during sorting and return in input row order.
inline constexpr ColumnSpec kEwaldColumn{ColDType::Acc, 1, ColGroup::Core, 0, kColMigrate | kColWriteBack};

namespace internal
{
inline bool is_ewald_column(std::string_view key)
{
    return std::ranges::find(kAtomEwald, key, &ColKey<AccReal>::key) != kAtomEwald.end();
}
} // namespace internal
} // namespace ATV::cpu
