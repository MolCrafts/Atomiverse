/// @file tests/mpi/potentials/test_dihedral_multi_harmonic.cpp
/// @brief Multi-rank test of `cpu::DihedralMultiHarmonic`: distributed dihedral energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(DihedralMultiHarmonic, ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks)
{
    expect_bonded_term_matches_brute_force(cpu::DihedralMultiHarmonic{{dihedral_Cn_eV()}}, ATV::kEnergyDihedral,
                                           &BondedEnergies::dihedral, "dihedral");
}

TEST(DihedralMultiHarmonic, ComputeRejectsOneOwnersInvalidTypeOnEightRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({8}));
    auto frame = make_axis_crossing_chains(24);
    frame.span(ATV::kAtom_dihedral_type)(1, 0) = 1;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_neighbor(cpu::md::NeighborList<>{6.0});
    sim.on(ATV::md::Phase::force).add(cpu::DihedralMultiHarmonic{{dihedral_Cn_eV()}});
    sim.build();
    EXPECT_THROW(sim.run(frame, 0), std::invalid_argument);
}
