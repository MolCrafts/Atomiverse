#include "atomiverse/cpu/scf/internal/ip_adc_density.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/adc_amplitudes.h"
#include <numeric>

namespace ATV::cpu::scf::internal
{
// Ionization ISR through second order (Schirmer, Cederbaum and Walter,
// Phys. Rev. A 28, 1237). Contract a one-body operator between equal
// right states. Each ordered pair of holes contributes the metric 2I-P
// once. O and V are the occupied and virtual MP2 Gram matrices.
// Cost O(o²v²(o+v)) once, then O(o²v²+o³v+ov³) per root.
xt::xtensor<double, 3> ip_adc_density(const xt::xtensor<double, 4>& g, const xt::xtensor<double, 4>& t,
                                      const xt::xtensor<double, 1>& eps, const xt::xtensor<double, 2>& right)
{
    using linalg::internal::gemm;
    using Matrix = xt::xtensor<double, 2>;
    const int o = static_cast<int>(t.shape(0));
    const int v = static_cast<int>(t.shape(2));
    const int m = o + v;
    const int roots = static_cast<int>(right.shape(0));
    const AdcAmplitudes amplitudes(g, t, eps);
    const auto& spin = amplitudes.spin;
    const auto& s = amplitudes.singles;
    Matrix occ = xt::empty<double>({o, o});
    Matrix vir = xt::empty<double>({v, v});
    const int width = o * v * v;
    // Pair exchange t_ijab = t_jiba makes the last virtual index usable
    // for V. Batch X_kab = sum_i u_i t_ikab over all roots.
    gemm('T', 'N', o, o, width, 1, spin.data(), width, t.data(), width, 0, occ.data(), o);
    gemm('N', 'T', v, v, o * o * v, 1, spin.data(), v, t.data(), v, 0, vir.data(), v);
    xt::xtensor<double, 4> x = xt::empty<double>({roots, o, v, v});
    gemm('N', 'N', width, roots, o, 1, t.data(), width, right.data(), static_cast<int>(right.shape(1)), 0, x.data(),
         width);
    xt::xtensor<double, 3> dm = xt::zeros<double>({roots, m, m});
    xt::xtensor<double, 3> w = xt::empty<double>({v, o, o});
    xt::xtensor<double, 3> y = xt::empty<double>({o, v, v});
    xt::xtensor<double, 3> ax = xt::empty_like(y);
    Matrix p = xt::empty<double>({o, v});
    for (int r = 0; r < roots; ++r)
    {
        const auto* u = &right(r, 0);
        const auto* z = u + o;
        const double q = std::inner_product(u, u + o, u, 0.);
        auto* oo = &dm(r, 0, 0);
        auto* vv = &dm(r, o, o);
        for (int i = 0; i < o; ++i)
        {
            const auto* row = &occ(i, 0);
            const double ou = std::inner_product(row, row + o, u, 0.);
            for (int j = 0; j < o; ++j)
            {
                dm(r, i, j) += (i == j ? 2. : 0.) - u[i] * u[j] - 2 * q * occ(i, j) + .5 * ou * u[j];
                dm(r, j, i) += .5 * ou * u[j];
            }
            for (int a = 0; a < v; ++a)
            {
                for (int b = 0; b < v; ++b)
                {
                    y(i, a, b) = x(r, i, b, a);
                    ax(i, a, b) = 2 * x(r, i, a, b) - y(i, a, b);
                }
            }
        }
        // X (2X-Y)^T on holes, minus both virtual contractions.
        const auto* xr = &x(r, 0, 0, 0);
        gemm('T', 'N', o, o, v * v, 1, ax.data(), v * v, xr, v * v, 1, oo, m);
        gemm('N', 'T', v, v, o * v, -1, ax.data(), v, xr, v, 1, vv, m);
        for (int i = 0; i < o; ++i)
        {
            for (int a = 0; a < v; ++a)
            {
                for (int b = 0; b < v; ++b)
                {
                    ax(i, a, b) = 2 * y(i, a, b) - x(r, i, a, b);
                }
            }
        }
        gemm('N', 'T', v, v, o * v, -1, ax.data(), v, y.data(), v, 1, vv, m);
        for (int a = 0; a < v; ++a)
        {
            const auto* za = z + a * o * o;
            auto* wa = &w(a, 0, 0);
            for (int i = 0; i < o; ++i)
            {
                for (int j = 0; j < o; ++j)
                {
                    w(a, i, j) = 2 * za[i * o + j] - za[j * o + i];
                }
                p(i, a) = std::inner_product(u, u + o, &w(a, i, 0), 0.);
            }
            // Remove both holes, -Z^T W - Z W^T.
            gemm('N', 'T', o, o, o, -1, wa, o, za, o, 1, oo, m);
            gemm('T', 'N', o, o, o, -1, wa, o, za, o, 1, oo, m);
            for (int b = 0; b < v; ++b)
            {
                dm(r, o + a, o + b) += 2 * q * vir(a, b);
            }
        }
        gemm('T', 'N', v, v, o * o, 1, z, o * o, w.data(), o * o, 1, vv, m);
        // Mixed block p + A p + 2q s - u (u^T s + t:W^T).
        for (int a = 0; a < v; ++a)
        {
            double projection = 0;
            for (int j = 0; j < o; ++j)
            {
                projection += u[j] * s(j, a);
                for (int k = 0; k < o; ++k)
                {
                    for (int b = 0; b < v; ++b)
                    {
                        projection += t(j, k, a, b) * w(b, k, j);
                    }
                }
            }
            for (int i = 0; i < o; ++i)
            {
                double value = p(i, a) + 2 * q * s(i, a) - u[i] * projection;
                for (int j = 0; j < o; ++j)
                {
                    value = std::inner_product(&spin(i, j, a, 0), &spin(i, j, a, 0) + v, &p(j, 0), value);
                }
                dm(r, i, o + a) = value;
                dm(r, o + a, i) = value;
            }
        }
    }
    return dm;
}
} // namespace ATV::cpu::scf::internal
