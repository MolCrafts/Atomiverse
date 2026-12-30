// Restricted IP and EA intermediates.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/eom_ip_ccsd_pack.h"
namespace ATV::cpu::scf::internal
{
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
ChargedIntermediates::ChargedIntermediates(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s,
                                           const xt::xtensor<double, 4>& doubles, const xt::xtensor<double, 1>& eps)
    : o(static_cast<int>(s.shape()[0])), v(static_cast<int>(s.shape()[1])), loo({s.shape()[0], s.shape()[0]}),
      lvv({s.shape()[1], s.shape()[1]}), f(s.shape()), h({s.shape()[0], s.shape()[0], s.shape()[0], s.shape()[1]}),
      a(doubles.shape()), b(doubles.shape())
{
    const auto& t = doubles;
    auto tau = [&](int i, int j, int d, int r) { return t(i, j, d, r) + s(i, d) * s(j, r); };
    auto ov = [&](int k, int d, int l, int r) { return 2 * e(k, o + d, l, o + r) - e(k, o + r, l, o + d); };
    for (int k = 0; k < o; ++k)
    {
        for (int d = 0; d < v; ++d)
        {
            double z = 0;
            for (int l = 0; l < o; ++l)
            {
                for (int r = 0; r < v; ++r)
                    z += ov(k, d, l, r) * s(l, r);
            }
            f(k, d) = z;
        }
        for (int i = 0; i < o; ++i)
        {
            double z = k == i ? eps(i) : 0;
            for (int l = 0; l < o; ++l)
            {
                for (int d = 0; d < v; ++d)
                {
                    z += (2 * e(l, o + d, k, i) - e(k, o + d, l, i)) * s(l, d);
                    for (int r = 0; r < v; ++r)
                        z += ov(k, d, l, r) * tau(i, l, d, r);
                    double y = e(l, o + d, k, i);
                    for (int r = 0; r < v; ++r)
                        y += s(i, r) * e(k, o + r, l, o + d);
                    h(k, l, i, d) = y;
                }
            }
            loo(k, i) = z;
        }
    }
    for (int m = 0; m < v; ++m)
    {
        for (int d = 0; d < v; ++d)
        {
            double z = m == d ? eps(o + d) : 0;
            for (int k = 0; k < o; ++k)
            {
                for (int r = 0; r < v; ++r)
                {
                    z += (2 * e(k, o + r, o + m, o + d) - e(k, o + d, o + m, o + r)) * s(k, r);
                    for (int l = 0; l < o; ++l)
                        z -= ov(k, d, l, r) * tau(k, l, m, r);
                }
            }
            lvv(m, d) = z;
        }
    }
    // W1ovvo and W1ovov, stored as (k,i,particle,contracted virtual).
    using linalg::internal::gemm;
    for (int k = 0; k < o; ++k)
    {
        for (int i = 0; i < o; ++i)
        {
            for (int m = 0; m < v; ++m)
            {
                for (int d = 0; d < v; ++d)
                {
                    a(k, i, m, d) = e(k, o + d, o + m, i);
                    b(k, i, m, d) = e(k, i, o + m, o + d);
                }
            }
            // Row-major G[d,r]=(kd|lr). In column-major BLAS the same
            // strided submatrix is G^T. Pair symmetry gives T_li = T_il^T.
            for (int l = 0; l < o; ++l)
            {
                const double* integral = &e(k, o, l, o);
                const double* amp = &t(i, l, 0, 0);
                const int stride = (o + v) * (o + v);
                gemm('T', 'N', v, v, v, 2, integral, stride, amp, v, 1, &a(k, i, 0, 0), v);
                gemm('N', 'N', v, v, v, -1, integral, stride, amp, v, 1, &a(k, i, 0, 0), v);
                gemm('T', 'T', v, v, v, -1, integral, stride, amp, v, 1, &a(k, i, 0, 0), v);
                gemm('N', 'T', v, v, v, -1, integral, stride, amp, v, 1, &b(k, i, 0, 0), v);
            }
        }
    }
}
void ChargedIntermediates::complete(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s)
{
    // Complete Wovvo and Wovov only after Wovoo has consumed W1.
    for (int k = 0; k < o; ++k)
    {
        for (int i = 0; i < o; ++i)
        {
            for (int m = 0; m < v; ++m)
            {
                for (int d = 0; d < v; ++d)
                {
                    for (int l = 0; l < o; ++l)
                    {
                        a(k, i, m, d) -= s(l, m) * h(l, k, i, d);
                        b(k, i, m, d) -= s(l, m) * h(k, l, i, d);
                    }
                    for (int r = 0; r < v; ++r)
                    {
                        a(k, i, m, d) += e(k, o + d, o + m, o + r) * s(i, r);
                        b(k, i, m, d) += e(k, o + r, o + m, o + d) * s(i, r);
                    }
                }
            }
        }
    }
}
} // namespace ATV::cpu::scf::internal
