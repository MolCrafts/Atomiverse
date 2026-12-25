/// @file cpu/linalg/density.h
/// @brief Density matrix from occupied molecular orbitals: P = factor C_occ C_occ^T.
///        Method-agnostic — shared by `cpu::scf` and `cpu::gpw`.
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV {
namespace cpu {
namespace linalg {

/// @brief Build density matrix P = factor * C_occ * C_occ^T.
/// @param C MO coefficient matrix [n x n_mo] (dimensionless).
/// @param n_occ Number of occupied orbitals.
/// @param n Basis dimension.
/// @param factor Occupancy: 2 for RHF (closed-shell), 1 per spin (UHF/UKS).
/// @return Complete column-major density [n x n] (dimensionless).
/// @throws std::invalid_argument on inconsistent dimensions or nonfinite factor.
RealMatrix build_density_matrix(const RealMatrix& C, int n_occ, int n,
                                double factor = 1.0);

} // namespace linalg
} // namespace cpu
} // namespace ATV
