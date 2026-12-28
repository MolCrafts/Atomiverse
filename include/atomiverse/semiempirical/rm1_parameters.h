/// @file semiempirical/rm1_parameters.h
/// @brief RM1 parameter accessors (same `AM1Parameter` shape as AM1).
///
/// Coverage v1: H, C, N, O, P, S. Unsupported Z returns null.
#pragma once

#include "atomiverse/semiempirical/am1_parameters.h"

namespace ATV {
namespace semiempirical {

/// @brief Return RM1 parameters for atomic number `z`, or null when absent.
const AM1Parameter* rm1_parameter(int z) noexcept;

/// @brief True when this build carries RM1 parameters for atomic number `z`.
bool rm1_has_parameter(int z) noexcept;

} // namespace semiempirical
} // namespace ATV
