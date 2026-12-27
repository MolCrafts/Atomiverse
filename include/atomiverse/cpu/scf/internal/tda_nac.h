#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu::scf::internal {

// M = C_left^T S_cross C_right, occupied columns first. Unit singlet
// amplitudes are rows with composite index a * occupied + i.
RealMatrix cis_overlap(const RealMatrix& m, int occupied,
                       const RealMatrix& left, const RealMatrix& right);

// Phase-align displaced columns and return O_ij - O_ji.
double aligned_difference(const RealMatrix& overlap, int i, int j);

} // namespace ATV::cpu::scf::internal
