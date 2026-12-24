/// @file tests/mpi/potentials/test_dihedral_multi_harmonic.cpp
/// @brief Multi-rank test of `cpu::DihedralMultiHarmonic`: distributed dihedral energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(DihedralMultiHarmonic,
     ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks) {
    expect_bonded_term_matches_brute_force(
        cpu::DihedralMultiHarmonic{{dihedral_Cn_eV()}}, ATV::kEnergyDihedral,
        &BondedEnergies::dihedral, "dihedral");
}
