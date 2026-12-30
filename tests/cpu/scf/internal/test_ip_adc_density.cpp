#include "atomiverse/cpu/scf/internal/ip_adc_density.h"
#include <cmath>
#include <gtest/gtest.h>

using ATV::cpu::scf::internal::ip_adc_density;

TEST(IpAdcDensity, IpAdcDensityRemovesOneElectronFromRotatedHole)
{
    // A single hole in (3|0> + 4|1>)/5 gives 2I - u u^T.
    const xt::xtensor<double, 2> right = {{0.6, 0.8, 0., 0., 0., 0.}};
    const auto d =
        ip_adc_density(xt::zeros<double>({3, 3, 1, 2}), xt::zeros<double>({2, 2, 1, 1}), {-2., -1., 1.}, right);
    EXPECT_NEAR(d(0, 0, 0), 1.64, 1e-14);
    EXPECT_NEAR(d(0, 1, 1), 1.36, 1e-14);
    EXPECT_NEAR(d(0, 0, 1), -0.48, 1e-14);
    EXPECT_NEAR(d(0, 1, 0), -0.48, 1e-14);
    EXPECT_EQ(d(0, 2, 2), 0.);
}

TEST(IpAdcDensity, IpAdcDensityCountsAntisymmetricPairOnce)
{
    // G has eigenvalue three here. One electron remains in each occupied
    // orbital and the promoted electron occupies the sole virtual.
    const double z = 1 / std::sqrt(6.);
    const xt::xtensor<double, 2> right = {{0., 0., 0., z, -z, 0.}};
    const auto d =
        ip_adc_density(xt::zeros<double>({3, 3, 1, 2}), xt::zeros<double>({2, 2, 1, 1}), {-2., -1., 1.}, right);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(d(0, i, j), i == j ? 1. : 0., 1e-14);
        }
    }
}

TEST(IpAdcDensity, IpAdcDensityIncludesBothSecondOrderSingles)
{
    // Hole 0 projects out only its own single. For spectator orbital 1,
    // 2 s_1a = 2 (3-1) (1/4) / (-1-1) = -1/2.
    xt::xtensor<double, 4> g = xt::zeros<double>({3, 3, 1, 2});
    xt::xtensor<double, 4> t = xt::zeros<double>({2, 2, 1, 1});
    g(2, 2, 0, 1) = 3;
    g(1, 1, 0, 1) = 1;
    t(1, 1, 0, 0) = .25;
    const xt::xtensor<double, 2> right = {{1., 0., 0., 0., 0., 0.}};
    const auto d = ip_adc_density(g, t, {-2., -1., 1.}, right);
    EXPECT_DOUBLE_EQ(d(0, 1, 2), -.5);
    EXPECT_DOUBLE_EQ(d(0, 2, 1), -.5);
    EXPECT_DOUBLE_EQ(d(0, 0, 2), 0.);
}
