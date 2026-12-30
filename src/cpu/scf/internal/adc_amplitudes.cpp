#include "atomiverse/cpu/scf/internal/adc_amplitudes.h"
#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf::internal
{
AdcAmplitudes::AdcAmplitudes(const xt::xtensor<double, 4>& g, const xt::xtensor<double, 4>& t,
                             const xt::xtensor<double, 1>& eps)
    : spin(xt::empty_like(t)), singles(xt::zeros<double>({t.shape(0), t.shape(2)}))
{
    using linalg::internal::gemm;
    const int o = static_cast<int>(t.shape(0));
    const int v = static_cast<int>(t.shape(2));
    for (int i = 0; i < o; ++i)
    {
        for (int j = 0; j < o; ++j)
        {
            for (int a = 0; a < v; ++a)
            {
                for (int b = 0; b < v; ++b)
                {
                    spin(i, j, a, b) = 2 * t(i, j, a, b) - t(j, i, a, b);
                }
            }
        }
    }

    // For each k contract (kd|ac) A_ikcd over cd and (lc|ki) A_klac
    // over lc. BLAS sees row-major panels transposed.
    xt::xtensor<double, 2> vv = xt::empty<double>({v, v * v});
    xt::xtensor<double, 2> oo = xt::empty<double>({o, o * v});
    xt::xtensor<double, 2> ov = xt::empty<double>({v, o * v});
    for (int k = 0; k < o; ++k)
    {
        for (int a = 0; a < v; ++a)
        {
            for (int c = 0; c < v; ++c)
            {
                for (int d = 0; d < v; ++d)
                {
                    vv(a, c * v + d) = g(o + a, o + c, d, k);
                }
                for (int l = 0; l < o; ++l)
                {
                    ov(a, l * v + c) = spin(k, l, a, c);
                }
            }
        }
        for (int i = 0; i < o; ++i)
        {
            for (int l = 0; l < o; ++l)
            {
                for (int c = 0; c < v; ++c)
                {
                    oo(i, l * v + c) = g(k, i, c, l);
                }
            }
        }
        gemm('T', 'N', v, o, v * v, 1, vv.data(), v * v, &spin(0, k, 0, 0), o * v * v, 1, singles.data(), v);
        gemm('T', 'N', v, o, o * v, -1, ov.data(), o * v, oo.data(), o * v, 1, singles.data(), v);
    }
    for (int i = 0; i < o; ++i)
    {
        for (int a = 0; a < v; ++a)
        {
            singles(i, a) /= eps(i) - eps(o + a);
        }
    }
}
} // namespace ATV::cpu::scf::internal
