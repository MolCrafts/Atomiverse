/// @file tests/mpi/potentials/test_bond_harmonic.cpp
/// @brief Multi-rank test of `cpu::BondHarmonic`: distributed bond energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(BondHarmonic, ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks) {
    expect_bonded_term_matches_brute_force(
        cpu::BondHarmonic{{bond_K_eV()}, {kBondR0}}, ATV::kEnergyBond,
        &BondedEnergies::bond, "bond");
}
