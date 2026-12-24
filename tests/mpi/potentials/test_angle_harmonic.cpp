/// @file tests/mpi/potentials/test_angle_harmonic.cpp
/// @brief Multi-rank test of `cpu::AngleHarmonic`: distributed angle energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(AngleHarmonic, ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks) {
    expect_bonded_term_matches_brute_force(
        cpu::AngleHarmonic{{angle_K_eV()}, {kAngleTheta0}}, ATV::kEnergyAngle,
        &BondedEnergies::angle, "angle");
}
