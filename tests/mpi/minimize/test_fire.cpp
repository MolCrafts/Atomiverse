/// @file tests/mpi/minimize/test_fire.cpp
/// @brief Multi-rank tests of `cpu::minimizer::FIRE`: one bad rank fails every
///        rank. Runs at N=2 and N=4.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/fire.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(FIRE, LaunchFailsEveryRankOnOneRanksNonfiniteForce) {
    atv_test::minimize::expect_one_bad_force_fails_every_rank<
        cpu::minimizer::FIRE>();
}
