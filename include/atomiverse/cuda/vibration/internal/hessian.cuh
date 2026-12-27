#pragma once

#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda::vib::internal {
// Refine modes and m eigenvalues in atomic units from column-major Cartesian curvature
// (eV/Å²), mass-weighted modes and per-atom inverse square root masses.
// Reuse the n × n projection buffer as scratch.
void refine_soft_modes(const double* matrix, double* modes, const double* inv,
                       double* values, int n, int m, double* scratch,
                       cudaStream_t stream);
} // namespace ATV::cuda::vib::internal
