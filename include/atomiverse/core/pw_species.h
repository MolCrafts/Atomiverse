#pragma once
#include "atomiverse/core/frame_schema.h"

namespace ATV {
/// @brief Optional zero-based index into PW's ordered NC providers.
/// Permute with atom rows. Without this field each Z needs a unique provider.
inline constexpr ColKey<int> kAtomPwSpecies{"atoms", "pw_species",
                                            kDynamicFieldId, ColDType::Int};
} // namespace ATV
