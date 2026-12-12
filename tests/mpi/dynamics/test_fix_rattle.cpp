/// @file tests/mpi/dynamics/test_fix_rattle.cpp
/// @brief Multi-rank constraint virial of `cpu::md::FixRattle`: each cross-rank
///        constrained pair is counted once. Runs at N=2 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "mpi/dynamics/cross_rank_virial_helpers.h"

using namespace ATV;

TEST(FixRattle, InitializeForcesCountsEachCrossRankPairOnce) {
    atv_test::dynamics::expect_cross_rank_initial_virial<cpu::md::FixRattle>();
}

TEST(FixRattle, LaunchKeepsZeroMolecularPressureAcrossRanks) {
    atv_test::dynamics::expect_cross_rank_zero_molecular_pressure<
        cpu::md::FixRattle>();
}
