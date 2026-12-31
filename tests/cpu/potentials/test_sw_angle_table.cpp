#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/internal/sw_angle_table.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using ATV::cpu::internal::SWAngleTable;
using ATV::potentials::internal::SWAngle;
using ATV::potentials::internal::SWLeg;
constexpr double degrees = 180 / ATV::units::pi;

TEST(SWAngleTable, ThreeBodyResamplesQuadraticEnergyAndSignedTorque)
{
    // U(t) = (t/10)^2 in degrees, Q(t) = -t/50. At 60 degrees the
    // linear interpolant between 45 and 90 is 40.5, the spline is exact.
    for (const bool spline : {false, true})
    {
        const SWAngleTable table(
            {{0, 10, 180}, {0, 1, 324}, {0, -.2, -3.6}, 5, spline ? "spline" : "linear", std::nullopt});
        constexpr SWLeg a{.5, .5, 3};
        constexpr SWLeg b{.25, .25, 5};
        const double energy = (spline ? 36 : 40.5) / 8;
        const double angular = -1.2 * degrees / (8 * std::sqrt(.75));
        SWAngle::Coefficients f{};
        EXPECT_NEAR(table.three_body(4, a, b, nullptr), energy, 1e-12);
        EXPECT_NEAR(table.three_body(4, a, b, &f), energy, 1e-12);
        EXPECT_NEAR(f.left, 3 * energy + angular / 8, 1e-12);
        EXPECT_NEAR(f.right, 5 * energy + angular / 32, 1e-12);
        EXPECT_NEAR(f.cross, angular / 8, 1e-12);
    }
}

TEST(SWAngleTable, ThreeBodyMatchesUnequalRadialFactors)
{
    // LAMMPS 22 Jul 2025 update 4, metal, sw/angle/table, run 0. AAB in a
    // 12 x 13 x 14 box at (.5,6,7), (2.6,6.63,7.27), (10.65,7.08,6.36).
    // I J K eps sigma a lambda gamma cos0 A B 4 0 0, with the two legs below.
    // Subtract the zero-table pe and gather_atoms("f") to isolate this angle.
    using ATV::potentials::internal::SWPair;
    const SWPair aa({2.1, 2, 1.8, 21, 1.2, -.333, 7, .6});
    const SWPair ab({2.1, 2, 1.8, 21, .85, -.333, 7, .6});
    const SWAngleTable table({{0, 31, 88, 134, 180},
                              {3.4, 1.82, .36, .88, 2.62},
                              {0, .046, .008, -.024, 0},
                              13,
                              "spline",
                              std::array{.0006, .0004}});
    const auto a = aa.leg(std::hypot(2.1, .63, .27));
    const auto b = ab.leg(std::hypot(-1.85, 1.08, -.64));
    SWAngle::Coefficients f{};
    const double energy = table.three_body(2.1 * (-1.85) + .63 * 1.08 - .27 * .64, a, b, &f);
    const double e3 = -4.129355440086698 + 4.172828647248622;
    const double fjx = .41858713979381923 - .3750938846537015;
    const double fkx = -.08851717642960866 + .07231703145625938;
    EXPECT_NEAR(energy, e3, 1e-8 * std::abs(e3));
    EXPECT_NEAR(2.1 * f.left + 1.85 * f.cross, fjx, 1e-8 * std::abs(fjx));
    EXPECT_NEAR(-1.85 * f.right - 2.1 * f.cross, fkx, 1e-8 * std::abs(fkx));
}

TEST(SWAngleTable, ThreeBodyUsesIndependentTorqueSlopesAndExactKnot)
{
    // Q(t) = t(180-t)/8100 with t in degrees. Equal energy samples with
    // zero end torque give a constant, independently of the supplied FP.
    const SWAngleTable table({{0, 180}, {7, 7}, {0, 0}, 13, "spline", std::array{1. / 45, -1. / 45}});
    constexpr SWLeg leg{1, 1, 0};
    SWAngle::Coefficients f{};
    EXPECT_DOUBLE_EQ(table.three_body(0, leg, leg, &f), 7);
    EXPECT_NEAR(f.cross, degrees, 1e-12);
    EXPECT_EQ(f.left, 0);
    EXPECT_EQ(f.right, 0);
}

TEST(SWAngleTable, ThreeBodySuppressesOnlyPolarTorque)
{
    const SWAngleTable table({{0, 180}, {1, 5}, {1, 1}, 2, "linear", std::nullopt});
    constexpr SWLeg leg{1, 1, 2};
    SWAngle::Coefficients f{};
    for (const double sign : {-1., 1.})
    {
        const double energy = sign > 0 ? 1 : 5;
        EXPECT_DOUBLE_EQ(table.three_body(sign * 1.000000000000001, leg, leg, &f), energy);
        EXPECT_EQ(f.left, 2 * energy);
        EXPECT_EQ(f.right, 2 * energy);
        EXPECT_EQ(f.cross, 0);
        const double c = sign * (1 - 0x1p-32);
        const double near = table.three_body(c, leg, leg, &f);
        EXPECT_TRUE(std::isfinite(near));
        EXPECT_NEAR(f.cross * std::sqrt(1 - c * c), degrees, 1e-12);
    }
}

TEST(SWAngleTable, ConstructorRejectsInvalidKnotsAndGrid)
{
    EXPECT_THROW(SWAngleTable({{0, 0, 180}, {1, 2, 3}, {1, 2, 3}, 4, "linear", std::nullopt}), std::invalid_argument);
    EXPECT_THROW(SWAngleTable({{0, 180}, {1, 2}, {1, 2}, 1, "spline", std::nullopt}), std::invalid_argument);
    EXPECT_THROW(SWAngleTable({{0, 180}, {1, 2}, {1, 2}, 3, "spline", std::array{1e308, 0.}}), std::invalid_argument);
}
} // namespace
