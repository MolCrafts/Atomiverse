// Column-major operations shared by the first and second core derivatives.
#pragma once
#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
namespace ATV::cpu::scf::internal::x2c
{
/// @brief Modified Dirac matrix and metric.
///
/// h = [[V, T], [T, W/(4c²)−T]], M = [[S, 0], [0, T/(2c²)]].
/// `h` and `m` are zero on entry; blocks that stay zero are not written.
inline void fill_modified_dirac(RealMatrix& h, RealMatrix& m, const RealMatrix& v, const RealMatrix& t,
                                const RealMatrix& w, const RealMatrix& s, double inv_4c2, double inv_2c2)
{
    const int n = static_cast<int>(v.shape(0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            h(i, j) = v(i, j);
            h(i, n + j) = t(i, j);
            h(n + i, j) = t(i, j);
            h(n + i, n + j) = w(i, j) * inv_4c2 - t(i, j);
            m(i, j) = s(i, j);
            m(n + i, n + j) = t(i, j) * inv_2c2;
        }
    }
}

/// @brief Picture-changed coefficient: large block over small block.
inline void write_fw(RealMatrix& c_fw, const RealMatrix& large, const RealMatrix& small)
{
    const int n = static_cast<int>(large.shape(0));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            c_fw(i, j) = large(i, j);
            c_fw(n + i, j) = small(i, j);
        }
    }
}

// The outer OpenMP loop owns whole derivatives. Use the panelled BLAS
// product inside each worker, keeping intermediates column-major.
inline RealMatrix product(const RealMatrix& a, const RealMatrix& b, char ta = 'N', char tb = 'N')
{
    const auto extent = [](const RealMatrix& x, int axis) { return static_cast<int>(x.shape(axis)); };
    const int m = extent(a, ta == 'N' ? 0 : 1);
    const int k = extent(a, ta == 'N' ? 1 : 0);
    const int n = extent(b, tb == 'N' ? 1 : 0);
    auto out = RealMatrix::from_shape({static_cast<std::size_t>(m), static_cast<std::size_t>(n)});
    linalg::internal::cdiis_product(ta, tb, m, n, k, a.data(), extent(a, 0), b.data(), extent(b, 0), out.data(), m);
    return out;
}

} // namespace ATV::cpu::scf::internal::x2c
