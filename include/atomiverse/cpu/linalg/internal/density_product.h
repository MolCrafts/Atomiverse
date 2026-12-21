/// @file cpu/linalg/internal/density_product.h
/// Output-column ownership transplanted from PySCF 2.15.1,
/// pyscf/lib/np_helper/npdot.c:121-136 (NPdgemm) and
/// pyscf/lib/np_helper/omp_reduce.c:25-41 (NPomp_split).
/// Copyright 2014-2018 The PySCF Developers. Apache-2.0.
/// Each owner's columns are further blocked to keep individual BLAS calls
/// small. Outputs are disjoint; there are no private matrices or reductions.
#pragma once

#include <algorithm>
#include <cstddef>
#include "atomiverse/cpu/linalg/internal/blas.h"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::linalg::internal {
// Both panels are transposed occupied-by-AO matrices with leading dimension k.
inline void density_product(int n, int k, double factor, const double* a,
                             const double* b, double* out) {
#ifdef _OPENMP
    if (!omp_in_parallel() && omp_get_max_threads() > 1) {
        #pragma omp parallel
        {
            const int team = omp_get_num_threads(), id = omp_get_thread_num();
            const int rest = n % team, block = n / team;
            const int begin = block * id + std::min(id, rest);
            const int end = begin + block + (id < rest);
            for (int column = begin; column < end; column += 16) {
                const int width = std::min(16, end - column);
                // Bound both output dimensions. Even a narrow column strip
                // can otherwise trigger another BLAS worker pool at large n.
                for (int row = 0; row < n; row += 128) {
                    const int height = std::min(128, n - row);
                    gemm('T', 'N', height, width, k, factor,
                         a + std::size_t(row) * k, k,
                         b + std::size_t(column) * k, k, 0.0,
                         out + row + std::size_t(n) * column, n);
                }
            }
        }
        return;
    }
#endif
    gemm('T', 'N', n, n, k, factor, a, k, b, k, 0.0, out, n);
}
} // namespace ATV::cpu::linalg::internal
