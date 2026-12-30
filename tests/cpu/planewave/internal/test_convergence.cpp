#include "atomiverse/cpu/planewave/internal/convergence.h"
#include <gtest/gtest.h>

using ATV::AccReal;
using ATV::cpu::pw::internal::band_residual_target;
using ATV::cpu::pw::internal::BandTolerance;
using ATV::cpu::pw::internal::final_band_solve_target;

TEST(Convergence, BandResidualTargetIsTenthOfScfTolerance)
{
    EXPECT_EQ(band_residual_target(1e-6), AccReal(1e-6) * AccReal(0.1));
    EXPECT_EQ(band_residual_target(1e-8), AccReal(1e-8) * AccReal(0.1));
}

TEST(Convergence, FixedBandSolveTargetPreservesTighterRequests)
{
    using ATV::cpu::pw::internal::fixed_band_solve_target;
    EXPECT_EQ(fixed_band_solve_target(AccReal(1e-7)), AccReal(1e-7) * AccReal(1e-3));
    EXPECT_EQ(fixed_band_solve_target(AccReal(1e-12)), AccReal(1e-13));
    EXPECT_EQ(fixed_band_solve_target(AccReal(1e-14)), AccReal(1e-14));
}

TEST(Convergence, FixedGridDensityTargetPreservesTighterRequests)
{
    using ATV::cpu::pw::internal::fixed_grid_density_target;
    EXPECT_EQ(fixed_grid_density_target(1e-9), 1e-9 * 1e-4);
    EXPECT_EQ(fixed_grid_density_target(1e-10), 2e-14);
    EXPECT_EQ(fixed_grid_density_target(1e-15), 1e-15);
}

TEST(Convergence, FinalBandSolveTargetIsHalfTheCertifiedResidual)
{
    EXPECT_EQ(final_band_solve_target(AccReal(1e-12)), AccReal(1e-12) * AccReal(0.5));
}

TEST(Convergence, FinalBandSolveTargetKeepsGuardDigitsAndCertificationMargin)
{
    EXPECT_EQ(final_band_solve_target(AccReal(1e-12), true), AccReal(1e-13));
    EXPECT_EQ(final_band_solve_target(AccReal(1e-14), true), AccReal(0.5e-14));
}

TEST(BandTolerance, ConstructorStartsLooseAboveTarget)
{
    const BandTolerance loose{1e-8};
    EXPECT_EQ(loose.current(), BandTolerance::kInitialHa);
    EXPECT_FALSE(loose.at_target());
    const BandTolerance coarse{1.0};
    EXPECT_EQ(coarse.current(), band_residual_target(1.0));
    EXPECT_TRUE(coarse.at_target());
}

TEST(BandTolerance, TightenTracksBestResidualAndRequiresStrictFinalSolve)
{
    BandTolerance threshold{1e-8};
    threshold.tighten(static_cast<AccReal>(2e-4));
    const auto tightened = threshold.current();
    EXPECT_EQ(tightened, BandTolerance::kTightening * AccReal(2e-4));
    threshold.tighten(static_cast<AccReal>(0.2));
    EXPECT_EQ(threshold.current(), tightened);
    EXPECT_FALSE(threshold.at_target());
    threshold.tighten(static_cast<AccReal>(1e-10));
    EXPECT_EQ(threshold.current(), band_residual_target(1e-8));
    EXPECT_TRUE(threshold.at_target());
}
