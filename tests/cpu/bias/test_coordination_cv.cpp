#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/bias/coordination_cv.h"

using ATV::cpu::bias::CoordinationCV;

TEST(CoordinationCV, ConstructorAllowsZeroOnsetAndDeclaresHalfList)
{
    const CoordinationCV cv(0, 7.5);
    EXPECT_DOUBLE_EQ(cv.switch_distance(), 0);
    EXPECT_DOUBLE_EQ(cv.cutoff(), 7.5);
    EXPECT_DOUBLE_EQ(cv.neighbor_cutoff(), 7.5);
    EXPECT_EQ(cv.neighbor_list_mode(), ATV::cpu::NeighborListMode::Half);
}

TEST(CoordinationCV, ConstructorRejectsInvalidSwitch)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(CoordinationCV(-1, 2), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(2, 2), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(2, 1), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(nan, 2), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(0, inf), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(0, 1e200), std::invalid_argument);
    EXPECT_THROW(CoordinationCV(0, 1e-310), std::invalid_argument);
}
