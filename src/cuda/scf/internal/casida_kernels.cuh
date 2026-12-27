#pragma once
#include "atomiverse/cpu/scf/rpa.h"
#include <cmath>

namespace ATV::cuda::scf::internal {
namespace {
__global__ void gaps(const double* eps, int o, int v, double* d, int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= o * v)
        return;
    int i = o <= v ? p % o : p / v;
    int a = o <= v ? p / o : p % v;
    double gap = eps[o + a] - eps[i];
    if (!isfinite(gap) || gap <= cpu::scf::internal::kAmBFloor) {
        atomicExch(error, 1);
        gap = 0;
    }
    d[p] = gap;
    d[o * v + p] = sqrt(gap);
}

__global__ void casida(double* k, const double* d, int m, double* diag,
                       int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= m || q > p)
        return;
    double& cell = k[p + size_t(m) * q];
    if (p == q)
        diag[p] = d[p] + 2 * cell;
    double value = d[m + p] * (4.0 * cell + (p == q ? d[p] : 0.0)) * d[m + q];
    if (!isfinite(value)) {
        atomicExch(error, 1);
        value = 0;
    }
    cell = value;
}

__global__ void roots(double* w, int m, int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m)
        return;
    if (error[1] || !isfinite(w[p]) || w[p] <= cpu::scf::internal::kOmega2Tol) {
        atomicExch(error, 1);
        w[p] = 0;
        return;
    }
    w[p] = sqrt(w[p]);
}
} // namespace
} // namespace ATV::cuda::scf::internal
