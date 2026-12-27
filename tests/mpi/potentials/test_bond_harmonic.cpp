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

TEST(BondHarmonic, ComputeRejectsOneUncoveredBondOnEightRanks) {
    ASSERT_TRUE(atv_test::world_size_is({8}));
    auto frame = make_axis_crossing_chains(24.0);
    // Only the rank owning atom 0 will encounter this type after partitioning.
    frame.span(ATV::kAtom_bond_type)(0, 0) = 1;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_neighbor(cpu::md::NeighborList<>{6.0});
    sim.on(ATV::md::Phase::force)
        .add(cpu::BondHarmonic{{bond_K_eV()}, {kBondR0}});
    sim.build();
    EXPECT_THROW(sim.run(frame, 1), std::invalid_argument);
}
