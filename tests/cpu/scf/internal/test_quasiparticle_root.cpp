/// @file tests/cpu/scf/internal/test_quasiparticle_root.cpp
/// @brief Unit tests of `cpu::scf::internal::solve_quasiparticle`
///        (cpu/scf/internal/quasiparticle_root.h).

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/internal/quasiparticle_root.h"

using ATV::cpu::scf::internal::solve_quasiparticle;

namespace
{

/// The root of w = e + t / (w - p) on the side of the pole where e lies. It is
/// the stronger of the two.
double main_peak(double e, double p, double t)
{
    const double half = 0.5 * (e - p);
    return 0.5 * (e + p) + std::copysign(std::sqrt(half * half + t), half);
}

} // namespace

TEST(SolveQuasiparticle, ReturnsTheCenterWithoutCorrelation)
{
    double root = 0;
    EXPECT_TRUE(solve_quasiparticle(-0.375, {}, root));
    EXPECT_EQ(root, -0.375);
}

TEST(SolveQuasiparticle, SelectsMainPeakBesidePole)
{
    double root = 0;
    EXPECT_TRUE(solve_quasiparticle(-0.5, {{-0.9, 0.01}}, root));
    EXPECT_NEAR(root, main_peak(-0.5, -0.9, 0.01), 1e-8);
    EXPECT_TRUE(solve_quasiparticle(-0.5, {{-0.4, 0.04}}, root));
    EXPECT_NEAR(root, main_peak(-0.5, -0.4, 0.04), 1e-8);
}

// With these two poles the equation is a cubic with the roots 0, 0.1 and 0.3 of
// the strengths 0.12, 0.07 and 0.81. A search that starts at an orbital energy
// of 0.05 ends at the weakest of them.
TEST(SolveQuasiparticle, SelectsTheStrongestOfThreeRoots)
{
    double root = 0;
    EXPECT_TRUE(solve_quasiparticle(0.25, {{0.12, 0.0048}, {0.03, 0.0063}}, root));
    EXPECT_NEAR(root, 0.3, 1e-8);
}

TEST(SolveQuasiparticle, TakesPolesOfOneEnergyTogether)
{
    double root = 0;
    EXPECT_TRUE(solve_quasiparticle(-0.5, {{-0.9, 0.004}, {-0.9, 0.0}, {-0.9, 0.006}}, root));
    EXPECT_NEAR(root, main_peak(-0.5, -0.9, 0.01), 1e-8);
}

TEST(SolveQuasiparticle, ReportsFailureOnNonfiniteSelfEnergy)
{
    double root = 0;
    EXPECT_FALSE(solve_quasiparticle(-0.5, {{std::numeric_limits<double>::infinity(), 0.1}}, root));
    EXPECT_FALSE(solve_quasiparticle(std::numeric_limits<double>::quiet_NaN(), {}, root));
}
