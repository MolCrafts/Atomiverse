/// @file tests/cpu/potentials/test_ewald_erfc.cpp
/// @brief Unit tests of the batched erfc / Gaussian and the Ewald pair factors
///        of cpu/potentials/ewald_erfc.h, against long-double references.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <xsimd/xsimd.hpp>

#include "atomiverse/cpu/potentials/ewald_erfc.h"

using namespace ATV;

namespace {
// erfc, e^{-x²} and the two pair factors in long double (glibc erfcl/expl).
struct Exact {
    long double erfc, expm, e, f;
};
Exact exact(double r2, double alpha) {
    const long double r = sqrtl(static_cast<long double>(r2));
    const long double x = alpha * r;
    const long double er = erfcl(x), em = expl(-x * x);
    return {er, em, er / r,
            (er + 1.1283791670955125738961589031L * x * em) / (r * r * r)};
}
} // namespace

TEST(EwaldErfc, EwaldErfcExpIsUlpAccurateOnEveryInterval) {
    using B = xsimd::batch<double>;
    constexpr int W = static_cast<int>(B::size);
    // Points on and next to every fdlibm interval boundary (0.25, 0.84375,
    // 1.25, 1/0.35) plus a dense sweep of [0, 6].
    std::vector<double> xs = {0.0,
                              1e-300,
                              1e-12,
                              0.25,
                              0.84375,
                              1.25,
                              2.857142448425293,
                              2.8571424484252935,
                              5.99};
    for (double b : {0.25, 0.84375, 1.25, 2.857142448425293})
        for (double s : {-1.0, 1.0})
            xs.push_back(std::nextafter(b, b + s));
    for (int k = 0; k <= 60000; ++k)
        xs.push_back(6.0 * k / 60000.0);
    // Probe the rest of the scaled tail down to exp(-625), still normal.
    for (int k = 1; k <= 1900; ++k)
        xs.push_back(6.0 + k / 100.0);
    while (xs.size() % W)
        xs.push_back(1.0);
    double worst_erfc = 0.0, worst_exp = 0.0;
    alignas(64) double in[W], erfc_out[W], exp_out[W];
    for (std::size_t k = 0; k < xs.size(); k += W) {
        for (int l = 0; l < W; ++l)
            in[l] = xs[k + l];
        B erfc_x, exp_m;
        const B xb = B::load_aligned(in);
        cpu::md::ewald_erfc_exp(xb, B(1.0) / xb, erfc_x, exp_m);
        erfc_x.store_aligned(erfc_out);
        exp_m.store_aligned(exp_out);
        for (int l = 0; l < W; ++l) {
            const long double x = in[l];
            worst_erfc = std::max(
                worst_erfc,
                static_cast<double>(fabsl(erfc_out[l] / erfcl(x) - 1.0L)));
            // exp(-x²) with x² split exactly (x² = hi + lo, |lo| ≤ ulp(hi)/2):
            // exp(-hi)·(1 - lo) is ~1 ulp on any platform, whereas
            // expl(-x*x) rounds x² first wherever long double is double
            // (Apple arm64), an x²·ε error of the reference itself.
            const double hi = in[l] * in[l];
            const double lo = std::fma(in[l], in[l], -hi);
            const long double exp_ref =
                static_cast<long double>(std::exp(-hi)) * (1.0L - lo);
            worst_exp = std::max(worst_exp, static_cast<double>(fabsl(
                                                exp_out[l] / exp_ref - 1.0L)));
        }
    }
    // A few ulp for exactly representable arguments (fdlibm: < 1 ulp; the
    // xsimd exponential adds its own).
    EXPECT_LT(worst_erfc, 1.5e-15);
    EXPECT_LT(worst_exp, 1.0e-15);
}

TEST(EwaldErfc, EwaldPairFactorsMatchExactFormulaAndPadding) {
    const double alpha = 0.35;
    const int W = cpu::md::ewald_batch_width();
    const int n = 3 * W + 1; // a partial last batch
    std::vector<double> r2(n + W, 1.0), e(n + W), f(n + W);
    for (int k = 0; k < n; ++k) {
        const double r = 0.4 + 11.0 * k / (n - 1);
        r2[k] = r * r;
    }
    cpu::md::ewald_pair_factors(r2.data(), n, alpha, e.data(), f.data());
    for (int k = 0; k < n; ++k) {
        const Exact ref = exact(r2[k], alpha);
        EXPECT_NEAR(e[k], static_cast<double>(ref.e),
                    4e-15 * static_cast<double>(ref.e))
            << "r2=" << r2[k];
        EXPECT_NEAR(f[k], static_cast<double>(ref.f),
                    4e-15 * static_cast<double>(ref.f))
            << "r2=" << r2[k];
    }
}
