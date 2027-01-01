/// @file src/cpu/semiempirical/dftb2_forces_common.h
/// @brief Accumulate the derivative of one bond into forces and strain.
#pragma once

#include "atomiverse/core/precision.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// The force on a from the bond a→b is ∂E/∂R; b feels the opposite.
inline void add_pair_force(const double (&dE_dR)[3], int a, int b, AccReal* fx, AccReal* fy, AccReal* fz)
{
    fx[a] += static_cast<AccReal>(dE_dR[0]);
    fy[a] += static_cast<AccReal>(dE_dR[1]);
    fz[a] += static_cast<AccReal>(dE_dR[2]);
    fx[b] -= static_cast<AccReal>(dE_dR[0]);
    fy[b] -= static_cast<AccReal>(dE_dR[1]);
    fz[b] -= static_cast<AccReal>(dE_dR[2]);
}

/// Add the bond R to ∂E/∂ε in the order xx, yy, zz, xy, xz, yz.
inline void add_bond_strain(const double (&dE_dR)[3], const double (&R)[3], double* dE_de)
{
    dE_de[0] += dE_dR[0] * R[0];
    dE_de[1] += dE_dR[1] * R[1];
    dE_de[2] += dE_dR[2] * R[2];
    dE_de[3] += dE_dR[0] * R[1] + dE_dR[1] * R[0];
    dE_de[4] += dE_dR[0] * R[2] + dE_dR[2] * R[0];
    dE_de[5] += dE_dR[1] * R[2] + dE_dR[2] * R[1];
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
