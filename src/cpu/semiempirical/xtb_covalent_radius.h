/// @file src/cpu/semiempirical/xtb_covalent_radius.h
/// @brief Covalent radii for the exponential coordination number.
#pragma once
#include "atomiverse/core/dispersion/dftd3_tables.h"
#include "atomiverse/core/unit_constants.h"
#include <iterator>
#include <stdexcept>
#include <string>

namespace ATV::cpu::semiempirical::internal::basis
{
inline constexpr double kA2Bohr = units::kAngstromInBohr;

/// @brief Covalent radius [Bohr] of the exponential coordination number:
///        4/3 of the Pyykkö–Atsumi single-bond radius.
inline double d3_rcov_bohr(int z)
{
    using dispersion::tables::kRcovPyykko;
    if (z < 1 || z > std::ssize(kRcovPyykko))
        throw std::runtime_error("xTB basis: no covalent radius for Z=" + std::to_string(z));
    return (4.0 / 3.0) * kRcovPyykko[z - 1] * kA2Bohr;
}

} // namespace ATV::cpu::semiempirical::internal::basis
