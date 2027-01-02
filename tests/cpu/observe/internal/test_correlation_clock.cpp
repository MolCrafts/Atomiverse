/// @file tests/cpu/observe/internal/test_correlation_clock.cpp
/// @brief Capture intervals in the integrator's run time units.

#include "atomiverse/cpu/observe/internal/correlation_clock.h"

#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using ATV::cpu::internal::CorrelationClock;

TEST(CorrelationClock, SetTimestepUsesIntegratorProductForRoundedDeclaration)
{
    CorrelationClock clock{0.3, 3};
    clock.set_timestep(0.1);
    EXPECT_EQ(clock.interval(), 3 * 0.1);
}

TEST(CorrelationClock, SetTimestepRejectsMismatchEvenForSmallIntervals)
{
    CorrelationClock clock{2e-15, 2};
    EXPECT_NO_THROW(clock.set_timestep(1e-15));
    EXPECT_THROW(clock.set_timestep(2e-15), std::invalid_argument);
}

TEST(CorrelationClock, SetTimestepRejectsNonfiniteProduct)
{
    CorrelationClock clock{1, 2};
    EXPECT_THROW(clock.set_timestep(std::numeric_limits<double>::max()), std::invalid_argument);
    EXPECT_THROW(clock.set_timestep(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(CorrelationClock, SetTimestepRejectsAccumulatedRoundingDrift)
{
    constexpr double eps = std::numeric_limits<double>::epsilon();
    CorrelationClock clock{1, 1};
    clock.set_timestep(1 + 2 * eps);
    EXPECT_THROW(clock.set_timestep(1 + 4 * eps), std::invalid_argument);
    EXPECT_EQ(clock.interval(), 1 + 2 * eps);
    clock.set_timestep(1 - eps);
    EXPECT_EQ(clock.interval(), 1 - eps);
}
