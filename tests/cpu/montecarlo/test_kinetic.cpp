/// @file tests/cpu/montecarlo/test_kinetic.cpp
/// @brief Unit tests of the kinetic event solvers (cpu/montecarlo/kinetic.h):
///        `EventSelector::draw` returns nothing for a zero total rate without
///        touching the RNG, and `LinearEventSelector`'s draw scales the
///        waiting time with the total rate while the selected event stays
///        the same.

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <random>
#include <stdexcept>

#include "atomiverse/core/random.h"
#include "atomiverse/cpu/montecarlo/kinetic.h"

using namespace ATV;

TEST(EventSelector, DrawReturnsNothingForZeroRatesWithoutConsumingRng)
{
    const std::array<double, 2> rates{0, 0};
    std::mt19937_64 rng{7};
    const auto initial = rng;
    cpu::mc::LinearEventSelector solver;
    EXPECT_FALSE(solver.draw(rates, rng));
    EXPECT_EQ(rng, initial);
}

TEST(LinearEventSelector, DrawEventScalesWaitingTimeWithoutChangingSelectedEvent)
{
    const std::array<double, 3> rates{0, 2, 3};
    const std::array<double, 3> scaled{0, 4, 6};
    std::mt19937_64 rng{7};
    std::mt19937_64 scaled_rng{7};
    cpu::mc::LinearEventSelector solver;
    const auto event = solver.draw(rates, rng);
    const auto other = solver.draw(scaled, scaled_rng);
    ASSERT_TRUE(event);
    ASSERT_TRUE(other);
    EXPECT_NE(event->index, 0u);
    EXPECT_EQ(event->index, other->index);
    EXPECT_GT(event->waiting_time, 0.0);
    EXPECT_DOUBLE_EQ(event->waiting_time, 2 * other->waiting_time);
}

TEST(LinearEventSelector, DrawEventSkipsPlateauAtExactBoundary)
{
    std::mt19937_64 rng{17};
    auto probe = rng;
    // Place the first cumulative boundary exactly at the next target.
    const double u = random::UniformReal{}(probe);
    const std::array rates{u, 0.0, 1.0 - u};
    cpu::mc::LinearEventSelector solver;
    const auto event = solver.draw(rates, rng);
    ASSERT_TRUE(event);
    EXPECT_EQ(event->index, 2u);
}

TEST(EventSelector, DrawRejectsOverflowBeforeConsumingRng)
{
    constexpr auto max_rate = std::numeric_limits<double>::max();
    const std::array rates{max_rate, max_rate};
    std::mt19937_64 rng{7};
    const auto initial = rng;
    cpu::mc::LinearEventSelector solver;
    EXPECT_THROW(solver.draw(rates, rng), std::overflow_error);
    EXPECT_EQ(rng, initial);
}
