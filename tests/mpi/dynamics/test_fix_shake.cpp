/// @file tests/mpi/dynamics/test_fix_shake.cpp
/// @brief Multi-rank constraint virial of `cpu::md::FixShake`: each cross-rank
///        constrained pair is counted once. Runs at N=2 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "mpi/dynamics/cross_rank_virial_helpers.h"

using namespace ATV;

TEST(FixShake, InitializeForcesCountsEachCrossRankPairOnce) {
    atv_test::dynamics::expect_cross_rank_initial_virial<cpu::md::FixShake>();
}

TEST(FixShake, LaunchKeepsZeroMolecularPressureAcrossRanks) {
    atv_test::dynamics::expect_cross_rank_zero_molecular_pressure<
        cpu::md::FixShake>();
}
