#pragma once

#include "atomiverse/core/frame_schema.h"

namespace ATV::minimizer {
/// @brief Three Cartesian components of distance reaction per atom [force].
inline constexpr ColKey<AccReal> kDistanceReaction{
    "atoms", "distance_reaction", kDynamicFieldId, ColDType::Acc};
/// @brief Three components of the mobile tangent energy gradient [force].
inline constexpr ColKey<AccReal> kProjectedGradient{
    "atoms", "projected_gradient", kDynamicFieldId, ColDType::Acc};
} // namespace ATV::minimizer
