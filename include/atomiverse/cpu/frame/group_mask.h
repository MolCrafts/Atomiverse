#pragma once

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu {
/// @brief Nonnegative per-atom group membership bits, imported from atoms.group_mask.
inline constexpr ColKey<int> kAtomGroupMask{"atoms", "group_mask",
                                            kDynamicFieldId, ColDType::Int};
} // namespace ATV::cpu
