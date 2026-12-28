/// @file core/dispersion/bohr.h
/// @brief The Bohr radius of the published D3 and XDM parameters.
#pragma once

namespace ATV::dispersion
{

/// @brief Bohr radius [Å] of the dispersion radii and cutoffs (CODATA 2006).
///
/// Radii and cutoffs in Å are part of the functional, so they keep the value they were
/// published with instead of following `core/unit_constants.h`.
inline constexpr double kBohrInAngstrom = 0.52917720859;

} // namespace ATV::dispersion
