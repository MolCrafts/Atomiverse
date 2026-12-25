/// @file cuda/scf/internal/cc_diis.cuh
/// @brief Block-local eight-vector CC amplitude DIIS with chronological retries.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::scf::internal {

// Unlike SCF DIIS, a failed solve discards one oldest pair and retries.
// One lane pivots the at-most 9x9 system. All lanes check the extrapolant
// before accepting a subspace, including when a finite weight overflows it.
__device__ inline int mix_amplitudes(int count, int available, int size,
                                     const double* gram, const double* history,
                                     double* t) {
    __shared__ double weights[9];
    __shared__ int failed;
    for (int m = available; m > 0; --m) {
        int start = (count + 1 - m) % 8;
        if (threadIdx.x == 0) {
            failed = 0;
            double a[9][10]{};
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) {
                    a[i][j] = gram[((start + i) % 8) * 8 + (start + j) % 8];
                    if (!isfinite(a[i][j]))
                        failed = 1;
                }
                a[i][m] = a[m][i] = -1;
            }
            a[m][m + 1] = -1;
            if (m == 1) {
                weights[0] = 1;
                failed = 0;
            } else {
                for (int k = 0; k <= m && !failed; ++k) {
                    int pivot = k;
                    for (int i = k + 1; i <= m; ++i)
                        if (fabs(a[i][k]) > fabs(a[pivot][k]))
                            pivot = i;
                    if (!isfinite(a[pivot][k]) || a[pivot][k] == 0) {
                        failed = 1;
                        break;
                    }
                    for (int j = k; j <= m + 1; ++j) {
                        double tmp = a[pivot][j];
                        a[pivot][j] = a[k][j];
                        a[k][j] = tmp;
                    }
                    for (int i = k + 1; i <= m; ++i) {
                        double f = a[i][k] / a[k][k];
                        for (int j = k + 1; j <= m + 1; ++j)
                            a[i][j] -= f * a[k][j];
                    }
                }
                for (int i = m; i >= 0 && !failed; --i) {
                    double b = a[i][m + 1];
                    for (int j = i + 1; j <= m; ++j)
                        b -= a[i][j] * weights[j];
                    weights[i] = b / a[i][i];
                    if (!isfinite(weights[i]))
                        failed = 1;
                }
            }
        }
        __syncthreads();
        int bad = failed;
        if (!bad) {
            for (int p = threadIdx.x; p < size; p += blockDim.x) {
                double sum = 0;
                for (int i = 0; i < m; ++i)
                    sum += weights[i]
                           * history[static_cast<size_t>((start + i) % 8) * size
                                     + p];
                t[p] = sum;
                if (!isfinite(sum))
                    bad = 1;
            }
        }
        if (!__syncthreads_or(bad))
            return m;
    }
    return 0;
}
} // namespace ATV::cuda::scf::internal
