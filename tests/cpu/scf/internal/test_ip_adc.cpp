#include "atomiverse/cpu/scf/internal/ip_adc.h"
#include <cmath>
#include <gtest/gtest.h>

using ATV::cpu::scf::internal::ip_adc_matrix;

TEST(IpAdc, IpAdcMatrixRetainsSignedMixedCouplingsAndExchangeMetric)
{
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
    const double t = std::numbers::sqrt3;
    for (int i : {2, 3})
    {
        int j = 5 - i;
        EXPECT_NEAR((1 + t) * h(i, 0) + (1 - t) * h(j, 0), (1 + 1 / t) * h(0, i) + (1 - 1 / t) * h(0, j), 1e-13);
    }
}

TEST(IpAdc, IpAdcMatrixMatchesGatherAfterZeroExtension)
{
    const xt::xtensor<double, 2> m = {{-5., 1.}, {1., -2.}};
    const xt::xtensor<double, 1> eps = {-4., -1., 2., 3.};
    xt::xtensor<double, 4> b = xt::arange<double>(16).reshape({2, 2, 2, 2});
    const auto full = ip_adc_matrix({2, 2, 2}, m, b, eps);
    const auto cvs = ip_adc_matrix({2, 2, 1}, m, b, eps);
    // Compare every basis vector. Drop hole 1 and both (a,1,1) rows.
    constexpr int keep[] = {0, 2, 3, 4, 6, 7, 8};
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < 7; ++j)
            EXPECT_EQ(cvs(i, j), full(keep[i], keep[j]));
    }
}

TEST(IpAdc, IpAdcRootsCountsMixedExchangeRootsAndRepeatedSatellites)
{
    const xt::xtensor<double, 2> m = {{-5., 0.}, {0., -2.}};
    const xt::xtensor<double, 1> eps = {-3., -3., 1., 2., 3., 4., 5., 6.};
    xt::xtensor<double, 4> b = xt::zeros<double>({2, 6, 2, 2});
    b(0, 0, 1, 0) = 1.;
    b(1, 0, 0, 0) = 3.;
    // B^T(2I-P)B = 14 on the first hole. Its coupled 2-by-2 block
    // has diagonal 5,7 and roots 6 ± sqrt(15).
    using ATV::cpu::scf::internal::ip_adc_roots;
    ATV::cpu::scf::internal::IpAdcVectors vectors;
    const auto low = ip_adc_roots({2, 6, 2}, m, b, eps, 2, &vectors);
    EXPECT_NEAR(low.at(0), 2., 1e-12);
    EXPECT_NEAR(low.at(1), 6. - std::sqrt(15.), 1e-12);
    const double gap = 7 - low.at(1);
    const double u = vectors.right(1, 0);
    EXPECT_NEAR(u * u * (1 + 14 / (gap * gap)), 1., 1e-12);
    EXPECT_NEAR(vectors.right(1, 3), u / gap, 1e-12);
    EXPECT_NEAR(vectors.right(1, 4), 3 * u / gap, 1e-12);
    EXPECT_NEAR(std::abs(vectors.right(0, 1)), 1., 1e-12);
    for (double residual : vectors.residual_norm_ha)
        EXPECT_LE(residual, 1e-12);
    const auto more = ip_adc_roots({2, 6, 2}, m, b, eps, 5, &vectors);
    for (int i = 0; i < 2; ++i)
        EXPECT_NEAR(low.at(i), more.at(i), 1e-12);
    for (int i = 2; i < 5; ++i)
        EXPECT_NEAR(more.at(i), 7., 1e-12);
}

TEST(IpAdc, IpAdcRootsPreservesIndependentColumnsAtRepeatedPoles)
{
    // Two equal hole energies and four uncoupled satellites at 2+1+1.
    const xt::xtensor<double, 2> m = {{-1., 0.}, {0., -1.}};
    const xt::xtensor<double, 1> eps = {-1., -1., 2.};
    ATV::cpu::scf::internal::IpAdcVectors vectors;
    const auto e =
        ATV::cpu::scf::internal::ip_adc_roots({2, 1, 2}, m, xt::zeros<double>({2, 1, 2, 2}), eps, 6, &vectors);
    const auto& x = vectors.right;
    for (int i = 0; i < 6; ++i)
    {
        EXPECT_DOUBLE_EQ(e[i], i < 2 ? 1. : 4.);
        EXPECT_NEAR(vectors.residual_norm_ha[i], 0., 1e-13);
        for (int j = 0; j < 6; ++j)
        {
            double gram = x(i, 3) * (x(j, 3) - x(j, 4)) + x(i, 4) * (x(j, 4) - x(j, 3));
            for (int k = 0; k < 6; ++k)
                gram += x(i, k) * x(j, k);
            EXPECT_NEAR(gram, i == j ? 1. : 0., 1e-13);
        }
    }
}
