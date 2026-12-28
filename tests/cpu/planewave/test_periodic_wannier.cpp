#include "atomiverse/cpu/planewave/periodic_wannier.h"
#include <gtest/gtest.h>
using ATV::cpu::pw::internal::link_deficit;
TEST(PeriodicWannier, LinkDeficitPreservesRotatedSingularValues) {
    // diag(1,1/2) times a complex unitary with equal moduli.
    const double a = std::sqrt(0.5);
    EXPECT_NEAR(link_deficit({a, {0, a}, {0, a / 2}, a / 2}, 2), 0.75, 1e-15);
}
TEST(PeriodicWannier, LinkDeficitRejectsInvalidDimensions) {
    EXPECT_THROW(link_deficit({}, 0), std::invalid_argument);
    EXPECT_THROW(link_deficit({1}, 2), std::invalid_argument);
}
