#pragma once
#include "atomiverse/cpu/vibration/nist_constants.h"
#include <cusolverDn.h>
#include <stdexcept>
#include <string>
namespace ATV::cuda::vib::internal {
static __global__ void weight(double* matrix, double* weighted,
                              const double* inv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i)
        return;
    double x = 0.5 * (matrix[i + j * n] + matrix[j + i * n]);
    matrix[i + j * n] = matrix[j + i * n] = x;
    weighted[i + j * n] = weighted[j + i * n] =
        x * cpu::vib::nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 * inv[i / 3]
        * inv[j / 3];
}

inline void solver_check(cusolverStatus_t code) {
    if (code != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("Vibration: cuSOLVER status "
                                 + std::to_string(code));
}

} // namespace ATV::cuda::vib::internal
