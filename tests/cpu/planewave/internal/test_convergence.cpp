#include "atomiverse/cpu/planewave/internal/convergence.h"
#include <gtest/gtest.h>

using ATV::AccReal;
using ATV::cpu::pw::internal::BandTolerance;

TEST(BandTolerance, TightenTracksBestResidualAndRequiresStrictFinalSolve) {
    const AccReal target = 1e-9;
    BandTolerance threshold{target};
    EXPECT_EQ(threshold.current(), AccReal(1e-3));
    threshold.tighten(AccReal(2e-4));
    const auto tightened = threshold.current();
    EXPECT_EQ(tightened, AccReal(0.1) * AccReal(2e-4));
    threshold.tighten(AccReal(0.2));
    EXPECT_EQ(threshold.current(), tightened);
    EXPECT_FALSE(threshold.at_target());
    threshold.tighten(AccReal(1e-10));
    EXPECT_EQ(threshold.current(), target);
    EXPECT_TRUE(threshold.at_target());
}
