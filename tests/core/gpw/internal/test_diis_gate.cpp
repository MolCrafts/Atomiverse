#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/gpw/internal/diis_gate.h"

using ATV::gpw::internal::diis_gate;

TEST(DiisGate, DiisGateAcceptsSmallEnergyChangesInEitherDirection) {
    EXPECT_TRUE(diis_gate(-2, -2.125, 0.0625, 0.25, 0.125));
    EXPECT_TRUE(diis_gate(-2, -1.875, 0.0625, 0.25, 0.125));
}

TEST(DiisGate, DiisGateRequiresPreviousEnergyAndBothStrictBounds) {
    const double first = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(diis_gate(first, -2, 0, 0.25, 0.125));
    EXPECT_FALSE(diis_gate(-2, -2.25, 0, 0.25, 0.125));
    EXPECT_FALSE(diis_gate(-2, -1.75, 0, 0.25, 0.125));
    EXPECT_FALSE(diis_gate(-2, -2, 0.125, 0.25, 0.125));
}
