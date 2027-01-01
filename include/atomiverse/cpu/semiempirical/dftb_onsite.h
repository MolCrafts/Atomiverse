/// @file cpu/semiempirical/dftb_onsite.h
/// @brief On-site shell integrals for DFTB.
#pragma once

#include <vector>

namespace ATV::cpu::semiempirical
{

/// @brief One element's on-site shell integrals in row-major order (s, p).
struct DftbOnsiteIntegral
{
    int z;                     ///< Atomic number (H, C, N or O).
    std::vector<double> uu_ha; ///< Parallel-spin integrals [Ha].
    std::vector<double> ud_ha; ///< Opposite-spin integrals [Ha].
};

} // namespace ATV::cpu::semiempirical
