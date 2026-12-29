/// @file cpu/linalg/internal/cdiis_product.h
/// Each thread owns a disjoint output panel. Panels bound both dimensions and
/// m*n*k, so every BLAS call stays below the size at which a threaded BLAS
/// would open a nested team, without changing process-wide OpenMP or BLAS
/// settings. There is no reduction over k.
#pragma once
#include "atomiverse/cpu/linalg/internal/blas.h"
#include <algorithm>
#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::cpu::linalg::internal
{
inline void cdiis_product(char ta, char tb, int m, int n, int k, const double* a, int lda, const double* b, int ldb,
                          double* out, int ldc)
{
    [[maybe_unused]] auto panels = [&](int row_begin, int row_end, int col_begin, int col_end) {
        // Full-k calls preserve each element's source accumulation. Bound the
        // volume even when k grows; a fixed narrow strip can still start a
        // nested pthread BLAS team. The smallest output is one element.
        const int width = std::max(1, std::min(16, 262144 / std::max(1, k)));
        for (int col = col_begin; col < col_end; col += width)
        {
            const int cols = std::min(width, col_end - col);
            const int height = std::max(1, std::min(128, 262144 / std::max(1, k) / cols));
            for (int row = row_begin; row < row_end; row += height)
            {
                gemm(ta, tb, std::min(height, row_end - row), cols, k, 1.0,
                     a + (ta == 'N' ? static_cast<std::size_t>(row) : static_cast<std::size_t>(row) * lda), lda,
                     b + (tb == 'N' ? static_cast<std::size_t>(col) * ldb : static_cast<std::size_t>(col)), ldb, 0.0,
                     out + row + static_cast<std::size_t>(col) * ldc, ldc);
            }
        }
    };
#ifdef _OPENMP
    if (omp_in_parallel())
    {
        // The caller already owns this output; never introduce a second team.
        panels(0, m, 0, n);
        return;
    }
    if (omp_get_max_threads() > 1 && static_cast<double>(m) * n * k >= 1048576)
    {
#pragma omp parallel
        {
            const int team = omp_get_num_threads();
            const int id = omp_get_thread_num();
            const bool rows = m > 2 * n;
            const int extent = rows ? m : n;
            const int rest = extent % team;
            const int block = extent / team;
            const int begin = block * id + std::min(id, rest);
            const int end = begin + block + static_cast<int>(id < rest);
            panels(rows ? begin : 0, rows ? end : m, rows ? 0 : begin, rows ? n : end);
        }
        return;
    }
#endif
    gemm(ta, tb, m, n, k, 1.0, a, lda, b, ldb, 0.0, out, ldc);
}
} // namespace ATV::cpu::linalg::internal
