#include "atomiverse/core/dispersion/internal/xdm.h"
#include <gtest/gtest.h>

#include <numbers>
namespace
{
using namespace ATV::dispersion::internal;
TEST(Xdm, HoleRootSatisfiesBothBranches)
{
    for (double y : {-1e8, -2., -1e-12, 0., 1e-12, 1., 1e9})
    {
        double x = hole_root(y);
        EXPECT_NEAR((1 - 2 / x) * std::exp(2 * x / 3), y, 5e-14 * (1 + std::abs(y)));
        EXPECT_EQ(x < 2, y < 0);
        EXPECT_EQ(x > 2, y > 0);
    }
}
TEST(Xdm, HoleRespectsThresholdAndZeroCurvature)
{
    EXPECT_EQ(hole(1e-10, 1), 0);
    EXPECT_NEAR(hole(1 / std::numbers::pi, 0), std::exp(-2. / 3), 1e-15);
}
TEST(Xdm, AccumulateClipsDisplacement)
{
    struct
    {
        double m1, m2, m3, volume, population;
    } m{};
    accumulate(m, 2, 3, 4);
    EXPECT_EQ(m.m1, 18);
    EXPECT_EQ(m.m2, 162);
    EXPECT_EQ(m.m3, 1458);
    EXPECT_EQ(m.volume, 54);
    EXPECT_EQ(m.population, 2);
}
TEST(Xdm, DampedPairReturnsAttractiveForceAtFixedCoefficients)
{
    // At r = 2 and D = 1, choose C_m = (m/2 - 2)(2^m + 1) for m = 6, 8, 10.
    // The energies are -1, -2, -3. The multiplier of R_j - R_i is
    // (dE/dr)/r = sum_m m |E_m| 2^(m-2) / (2^m + 1).
    const struct
    {
        double c6, c8, c10, radius;
    } pair{65, 514, 3075, 1};
    const auto result = damped_pair(pair, 4);
    EXPECT_DOUBLE_EQ(result.energy, -6);
    EXPECT_DOUBLE_EQ(result.force, 96. / 65 + 1024. / 257 + 7680. / 1025);
}
} // namespace
