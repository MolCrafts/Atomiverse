/// @file cpu/linalg/density.cpp
/// Density product adapted from PySCF 2.15.1, pyscf/scf/hf.py:879-892,
/// make_rdm1; Copyright PySCF Developers, Apache-2.0.
#include "atomiverse/cpu/linalg/density.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/linalg/internal/density_product.h"

namespace ATV::cpu::linalg {

RealMatrix build_density_matrix(const RealMatrix& C, int n_occ, int n,
                                double factor) {
    if (n < 0 || n_occ < 0 || C.shape()[0] != static_cast<std::size_t>(n)
        || static_cast<std::size_t>(n_occ) > C.shape()[1]
        || !std::isfinite(factor))
        throw std::invalid_argument(
            "build_density_matrix: inconsistent C/occupied/basis dimensions "
            "or nonfinite occupancy factor");
    if (n_occ == 0 || n == 0)
        return xt::zeros<double>({n, n});

    // DGEMM writes both triangles directly into the return layout. Larger
    // spaces use cache-blocked transposed panels and the T,N BLAS execution
    // path; the small contiguous occupied prefix needs no packing.
    RealMatrix density = RealMatrix::from_shape(
        {static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    if (n >= 256) {
        RealMatrix panel = RealMatrix::from_shape(
            {static_cast<std::size_t>(n_occ), static_cast<std::size_t>(n)});
        for (int begin = 0; begin < n; begin += 16)
            for (int j = 0; j < n_occ; ++j)
                for (int i = begin; i < std::min(n, begin + 16); ++i)
                    panel.data()[j + std::size_t(n_occ) * i] =
                        C.data()[i + std::size_t(n) * j];
        internal::density_product(n, n_occ, factor, panel.data(), panel.data(),
                                  density.data());
    } else {
        internal::gemm('N', 'T', n, n, n_occ, factor, C.data(), n, C.data(), n,
                       0.0, density.data(), n);
    }
    return density;
}

} // namespace ATV::cpu::linalg
