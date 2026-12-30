#pragma once

#include "atomiverse/cpu/frame/column.h"

namespace ATV::cpu
{
/// @brief Dimensionless Hirshfeld third-moment ratio V / V_free in Frame order.
inline constexpr ColKey<AccReal> kAtomHirshfeldRatio{"atoms", "hirshfeld_ratio", kDynamicFieldId, ColDType::Acc};
/// @brief Optional input that follows the atom through sorting.
inline constexpr ColumnSpec kHirshfeldRatioColumn{ColDType::Acc, 1, ColGroup::Core, 0, kColMigrate};
} // namespace ATV::cpu
