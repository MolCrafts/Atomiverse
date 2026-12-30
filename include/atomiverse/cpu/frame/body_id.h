#pragma once

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu
{
/// @brief Positive rigid body membership from atoms.body_id, independent of type and bonds.
inline constexpr ColKey<int> kAtomBodyId{"atoms", "body_id", kDynamicFieldId, ColDType::Int};
} // namespace ATV::cpu
