/// @file cpu/scf/slater_determinant.cpp
/// Occupied selection and one-sided weighting transplanted from PySCF
/// 2.15.1, pyscf/scf/hf.py:879-892 and pyscf/scf/uhf.py:191-206,
/// make_rdm1; Copyright PySCF Developers, Apache-2.0.
#include "atomiverse/cpu/scf/slater_determinant.h"

#include <algorithm>
#include <array>

#include "atomiverse/cpu/linalg/internal/density_product.h"

namespace ATV::cpu::scf {

RealMatrix SlaterDeterminant::density_of_(const Channel& ch) {
    const int n = static_cast<int>(ch.C.shape()[0]);
    int occupied = 0;
    for (double f : ch.occupation)
        if (f > 0.0)
            ++occupied;
    if (occupied == 0 || n == 0)
        return xt::zeros<double>({n, n});

    // For larger AO spaces, pack the occupied panels transposed in small row
    // blocks. This changes BLAS execution from N,T to T,N while preserving
    // PySCF's same one-sided weighted product and column-major output.
    const bool transposed = n >= 256;
    const auto shape =
        transposed
            ? std::array<std::size_t, 2>{static_cast<std::size_t>(occupied),
                                         static_cast<std::size_t>(n)}
            : std::array<std::size_t, 2>{static_cast<std::size_t>(n),
                                         static_cast<std::size_t>(occupied)};
    RealMatrix selected = RealMatrix::from_shape(shape);
    RealMatrix weighted = RealMatrix::from_shape(shape);
    if (transposed) {
        for (int begin = 0; begin < n; begin += 16) {
            int column = 0;
            for (std::size_t j = 0; j < ch.occupation.size(); ++j) {
                const double f = ch.occupation(j);
                if (f == 0.0)
                    continue; // Exclude the column before reading coefficients.
                const double* source = ch.C.data() + j * n;
                for (int i = begin; i < std::min(n, begin + 16); ++i) {
                    const auto offset = column + std::size_t(occupied) * i;
                    selected.data()[offset] = source[i];
                    weighted.data()[offset] = source[i] * f;
                }
                ++column;
            }
        }
    } else {
        int column = 0;
        for (std::size_t j = 0; j < ch.occupation.size(); ++j) {
            const double f = ch.occupation(j);
            if (f == 0.0)
                continue;
            const double* source = ch.C.data() + j * n;
            double* right = selected.data() + std::size_t(column) * n;
            double* left = weighted.data() + std::size_t(column) * n;
            for (int i = 0; i < n; ++i) {
                right[i] = source[i];
                left[i] = source[i] * f;
            }
            ++column;
        }
    }
    RealMatrix density = RealMatrix::from_shape(
        {static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    if (transposed)
        linalg::internal::density_product(n, occupied, 1.0, weighted.data(),
                                          selected.data(), density.data());
    else
        linalg::internal::gemm('N', 'T', n, n, occupied, 1.0, weighted.data(),
                               n, selected.data(), n, 0.0, density.data(), n);
    return density;
}

} // namespace ATV::cpu::scf
