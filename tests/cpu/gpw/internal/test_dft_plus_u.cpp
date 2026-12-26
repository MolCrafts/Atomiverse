#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"

namespace {
using ATV::cpu::gpw::internal::NetMullikenBlock;
using ATV::cpu::linalg::RealMatrix;

TEST(NetMullikenBlock, ApplyDifferentiatesCrossContractions) {
    RealMatrix p = {{0.4, 0.8, 0.2}, {0.8, 0.5, 0.1}, {0.2, 0.1, 0.6}};
    RealMatrix s = {{1., 0.1, -0.3}, {0.1, 1., 0.2}, {-0.3, 0.2, 1.}};
    RealMatrix q = xt::zeros<double>({2, 2});
    RealMatrix h = xt::zeros<double>({3, 3});
    auto energy = [&]() {
        h.fill(0.);
        return NetMullikenBlock({0, 2}, 2., s).apply(h, p, q);
    };
    EXPECT_NEAR(energy(), 0.48 - 2 * 0.0036, 1e-15);
    EXPECT_DOUBLE_EQ(q(0, 1), -0.06);
    EXPECT_DOUBLE_EQ(h(1, 1), 0.);
    const double dp = h(0, 2) + h(2, 0);
    const double ds = -4 * q(0, 1) * p(0, 2);
    auto derivative = [&](RealMatrix& m) {
        constexpr double step = 1e-5;
        const double original = m(0, 2);
        m(0, 2) = m(2, 0) = original + step;
        double plus = energy();
        m(0, 2) = m(2, 0) = original - step;
        double minus = energy();
        m(0, 2) = m(2, 0) = original;
        return (plus - minus) / (2 * step);
    };
    EXPECT_NEAR(derivative(p), dp, 1e-10);
    EXPECT_NEAR(derivative(s), ds, 1e-10);
}
} // namespace
