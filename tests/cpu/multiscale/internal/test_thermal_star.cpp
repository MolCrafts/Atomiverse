/// @file tests/cpu/multiscale/internal/test_thermal_star.cpp
/// @brief Analytic temperature modes on a star with fixed conductance fractions.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_star.h"

namespace
{
using ATV::cpu::multiscale::internal::thermal_star;

TEST(ThermalStar, ThermalStarExchangesHeatThroughOneActiveLeafInBothDirections)
{
    // The temperature difference decays at rate 1/C0 + 1/C1 per integrated conductance.
    const std::array c{2., 3., 4.};
    const std::array w{1., 0.};
    for (const auto leaf : {145., 870.})
    {
        const std::array t{320., leaf, 12.};
        const auto out = thermal_star(c, t, w, 0.75);
        const double rate = 0.5 + 1. / 3;
        const double heat = (leaf - 320) * -std::expm1(-0.75 * rate) / rate;
        ASSERT_EQ(out.size(), t.size());
        EXPECT_NEAR(out[0], 320 + heat / 2, 1e-12);
        EXPECT_NEAR(out[1], leaf - heat / 3, 1e-12);
        EXPECT_EQ(out[2], t[2]);
    }
}

TEST(ThermalStar, ThermalStarRelaxesLeafDifferencesEvenAtZeroNetHeat)
{
    const std::array c{2., 3., 3.};
    const std::array t{320., 160., 480.};
    const std::array w{0.5, 0.5};
    const auto out = thermal_star(c, t, w, 6);
    const double contrast = 160 * std::exp(-1.);
    EXPECT_NEAR(out[0], 320, 1e-12);
    EXPECT_NEAR(out[1], 320 - contrast, 1e-12);
    EXPECT_NEAR(out[2], 320 + contrast, 1e-12);
}

TEST(ThermalStar, ThermalStarEquilibratesOnlyConnectedNodesAndPreservesStationaryStates)
{
    const std::array c{1., 2., 8., 3.};
    const std::array t{20., 50., 10., 100.};
    const std::array w{0.25, 0., 0.75};
    EXPECT_EQ(thermal_star(c, t, w, 0), std::vector<double>(t.begin(), t.end()));
    const std::vector<double> equilibrium{70., 70., 10., 70.};
    EXPECT_EQ(thermal_star(c, t, w, 1e100), equilibrium);
    EXPECT_EQ(thermal_star(c, equilibrium, w, 0.3), equilibrium);
}

TEST(ThermalStar, ThermalStarRetainsFiniteDecayWhenOneRateIsExtremelyFast)
{
    // Nine unit capacities equilibrate rapidly to 4020/9. The tenth is
    // connected to this group by one weak edge, with contrast decay 1 + 1/9.
    // The finite fast-time correction is O(weak), far below the tolerance.
    const std::vector<double> c(10, 1);
    const std::array t{320., 780., 180., 500., 220., 610., 210., 380., 400., 600.};
    std::vector<double> w(9, 0.125);
    for (double weak : {1e-36, 0x1p-253})
    {
        w[1] = weak;
        const auto out = thermal_star(c, t, w, 0.75 / weak);
        const double decay = std::exp(-0.75 * 10 / 9);
        for (std::size_t i = 0; i < t.size(); ++i)
            EXPECT_NEAR(out[i], 420 + (i == 2 ? -240 : 240. / 9) * decay, 1e-9);
    }
    w[1] = 0x1p-254;
    EXPECT_THROW((void)thermal_star(c, t, w, 0.75 / w[1]), std::invalid_argument);
}

TEST(ThermalStar, ThermalStarResolvesEqualSubnormalCapacityAndConductance)
{
    const auto tiny = std::numeric_limits<double>::denorm_min();
    const std::array c{1., tiny};
    const std::array t{320., 780.};
    const auto out = thermal_star(c, t, std::array{1.}, tiny);
    EXPECT_EQ(out[0], 320);
    EXPECT_NEAR(out[1], 320 + 460 * std::exp(-1.), 1e-12);
}

TEST(ThermalStar, ThermalStarValidatesDisconnectedAndInsulatedData)
{
    const std::array c{1., 2., 3.};
    const std::array t{100., 300., 400.};
    const std::array w{1., 0.};
    EXPECT_THROW((void)thermal_star({}, {}, {}, 0), std::invalid_argument);
    EXPECT_THROW((void)thermal_star(c, {}, w, 0), std::invalid_argument);
    EXPECT_THROW((void)thermal_star(c, t, {}, 0), std::invalid_argument);
    for (double value : {-1., 0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        const std::array bad{1., 2., value};
        EXPECT_THROW((void)thermal_star(bad, t, w, 0), std::invalid_argument);
        EXPECT_THROW((void)thermal_star(c, bad, w, 0), std::invalid_argument);
        if (value != 0)
        {
            EXPECT_THROW((void)thermal_star(c, t, w, value), std::invalid_argument);
            EXPECT_THROW((void)thermal_star(c, t, std::array{1 - value, value}, 0), std::invalid_argument);
        }
    }
    for (auto invalid : {std::array{0., 0.}, std::array{1., 2e-12}, std::array{1., -1e-18}})
        EXPECT_THROW((void)thermal_star(c, t, invalid, 0), std::invalid_argument);
}
} // namespace
