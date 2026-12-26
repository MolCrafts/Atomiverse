#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/point_charges.h"

namespace ATV::cpu::scf::internal {

TEST(PointChargeEmbedding, ConstructorRejectsNonfiniteCharge) {
    EXPECT_THROW(PointChargeEmbedding(
                     {{0, 0, 1, std::numeric_limits<double>::quiet_NaN()}}),
                 std::invalid_argument);
}

TEST(PointChargeEmbedding, NuclearEnergyScalesFractionalChargeInBohr) {
    const PointChargeEmbedding sites({{0, 0, 2, -0.25}});
    EXPECT_DOUBLE_EQ(sites.nuclear_energy({{8, {0, 0, 0}}}),
                     -1 / units::kAngstromInBohr);
}

TEST(PointChargeEmbedding, NuclearEnergyRejectsSiteOnNucleus) {
    const PointChargeEmbedding sites({{0, 0, 0, 0.5}});
    EXPECT_THROW((void)sites.nuclear_energy({{1, {0, 0, 0}}}),
                 std::invalid_argument);
}

TEST(PointChargeEmbedding, SelfEnergyRejectsCoincidentSites) {
    const PointChargeEmbedding sites({{0, 0, 1, 0.5}, {0, 0, 1, -0.5}});
    EXPECT_THROW((void)sites.self_energy(), std::invalid_argument);
}

TEST(PointChargeEmbedding, AccumulateSelfGradientAddsOppositePairDerivatives) {
    const PointChargeEmbedding sites({{0, 0, 3, 0.5}, {0, 0, -3, -0.5}});
    xt::xtensor<double, 2> gradient = xt::ones<double>({2, 3});
    sites.accumulate_self_gradient(gradient);
    const double r = 6 * units::kAngstromInBohr;
    EXPECT_DOUBLE_EQ(gradient(0, 2), 1 + 0.25 / (r * r));
    EXPECT_DOUBLE_EQ(gradient(1, 2), 1 - 0.25 / (r * r));
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(gradient(i, 0), 1);
        EXPECT_EQ(gradient(i, 1), 1);
    }
}

} // namespace ATV::cpu::scf::internal
