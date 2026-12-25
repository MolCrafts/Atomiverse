#pragma once

#include "atomiverse/core/frame_schema.h"

namespace ATV::minimizer {

/// @brief Optional runtime atoms.fixed scalar for fixed-cell minimization.
/// Insert before the run and leave unchanged. Zero means mobile and one
/// fixes all three Cartesian coordinates. Absence leaves every atom mobile.
/// Physical masses and reaction forces remain on the Frame. Use a single
/// rank. With a neighbor list, anchors must be invariant under box wrapping.
/// @code
/// frame.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core,
///                                       0, kColNone, kDynamicFieldId});
/// frame.span(ATV::minimizer::kAtomFixed)[0] = 1;
/// @endcode
inline constexpr ColKey<int> kAtomFixed{"atoms", "fixed", kDynamicFieldId,
                                        ColDType::Int};

} // namespace ATV::minimizer
