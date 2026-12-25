#include "atomiverse/cpu/scf/internal/ip_adc.h"
#include <cmath>
#include <gtest/gtest.h>

using ATV::cpu::scf::internal::ip_adc_matrix;

TEST(IpAdc, IpAdcMatrixRetainsSignedMixedCouplingsAndExchangeMetric) {
    const xt::xtensor<double, 2> m = {{-5., 1.}, {1., -2.}};
    const xt::xtensor<double, 1> eps = {-4., -1., 2.};
    xt::xtensor<double, 4> b = xt::zeros<double>({2, 1, 2, 2});
    b(0, 0, 1, 0) = 3.;
    b(1, 0, 0, 0) = 7.;
    const auto h = ip_adc_matrix({2, 1, 1}, m, b, eps);
    ASSERT_EQ(h.shape(0), 4u);
    EXPECT_EQ(h(0, 0), 5.);
    EXPECT_EQ(h(1, 1), 10.);
    EXPECT_EQ(h(2, 2), 7.);
    EXPECT_EQ(h(3, 3), 7.);
    EXPECT_EQ(h(2, 0), -3.);
    EXPECT_EQ(h(3, 0), -7.);
    EXPECT_EQ(h(0, 2), 1.);
    EXPECT_EQ(h(0, 3), -11.);
    // Multiplying B by S and the upper block by S^-1 gives transposes.
    const double t = std::sqrt(3.);
    for (int i : {2, 3}) {
        int j = 5 - i;
        EXPECT_NEAR((1 + t) * h(i, 0) + (1 - t) * h(j, 0),
                    (1 + 1 / t) * h(0, i) + (1 - 1 / t) * h(0, j), 1e-13);
    }
}

TEST(IpAdc, IpAdcMatrixMatchesGatherAfterZeroExtension) {
    const xt::xtensor<double, 2> m = {{-5., 1.}, {1., -2.}};
    const xt::xtensor<double, 1> eps = {-4., -1., 2., 3.};
    xt::xtensor<double, 4> b = xt::arange<double>(16).reshape({2, 2, 2, 2});
    const auto full = ip_adc_matrix({2, 2, 2}, m, b, eps);
    const auto cvs = ip_adc_matrix({2, 2, 1}, m, b, eps);
    // Compare every basis vector. Drop hole 1 and both (a,1,1) rows.
    constexpr int keep[] = {0, 2, 3, 4, 6, 7, 8};
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j)
            EXPECT_EQ(cvs(i, j), full(keep[i], keep[j]));
}
