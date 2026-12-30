/// @file cpu/semiempirical/basis_data/xtb_units.h
/// @brief The energy unit of the published GFN and IPEA-xTB parameters.
#pragma once

namespace ATV::cpu::semiempirical::basis_data
{

/// @brief eV to Hartree for the xTB levels (CODATA 2010).
///
/// The levels are published in eV and were fitted with this value, so it stays apart from
/// `core/unit_constants.h`.
inline constexpr double kXtbEvInHartree = 1.0 / 27.21138505;

} // namespace ATV::cpu::semiempirical::basis_data
