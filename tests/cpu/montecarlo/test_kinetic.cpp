/// @file tests/cpu/montecarlo/test_kinetic.cpp
/// @brief Unit tests of the kinetic event solvers (cpu/montecarlo/kinetic.h):
///        `KineticSolver::draw` returns nothing for a zero total rate without
///        touching the RNG, and `LinearKineticSolver`'s draw scales the
///        waiting time with the total rate while the selected event stays
///        the same.

#include <gtest/gtest.h>

#include <array>
#include <random>

#include "atomiverse/cpu/montecarlo/kinetic.h"

using namespace ATV;

TEST(KineticSolver, DrawReturnsNothingForZeroRatesWithoutConsumingRng) {
    const std::array<double, 2> rates{0, 0};
    std::mt19937_64 rng{7};
    const auto initial = rng;
    cpu::mc::LinearKineticSolver solver;
    EXPECT_FALSE(solver.draw(rates, rng));
    EXPECT_EQ(rng, initial);
}

TEST(LinearKineticSolver,
     DrawEventScalesWaitingTimeWithoutChangingSelectedEvent) {
    const std::array<double, 3> rates{0, 2, 3};
    const std::array<double, 3> scaled{0, 4, 6};
    std::mt19937_64 rng{7};
    std::mt19937_64 scaled_rng{7};
    cpu::mc::LinearKineticSolver solver;
    const auto event = solver.draw(rates, rng);
    const auto other = solver.draw(scaled, scaled_rng);
    ASSERT_TRUE(event);
    ASSERT_TRUE(other);
    EXPECT_NE(event->index, 0u);
    EXPECT_EQ(event->index, other->index);
    EXPECT_GT(event->waiting_time, 0.0);
    EXPECT_DOUBLE_EQ(event->waiting_time, 2 * other->waiting_time);
}
