/// @file tests/mpi/potentials/test_bond_harmonic.cpp
/// @brief Multi-rank test of `cpu::BondHarmonic`: distributed bond energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(BondHarmonic, ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks) {
    expect_bonded_term_matches_brute_force(
        cpu::BondHarmonic{{bond_K_eV()}, {kBondR0}}, ATV::kEnergyBond,
        &BondedEnergies::bond, "bond");
}

TEST(BondHarmonic, ComputeRejectsInvalidTypeOnOneOwnerOnEightRanks) {
    ASSERT_TRUE(atv_test::world_size_is({8}));
    cpu::Context ctx;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.mpi_size);
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    ctx.md.dd = &dd;
    auto f = jittered_chain(2, 1.0, 12.0);
    dd.tag_to_local = f.meta.get(cpu::kTagIndex);
    cpu::BondHarmonic bond({3}, {1});
    bond.build({ctx, f});
    bond.launch({ctx, f, 0, 0});
    // Only rank zero rebuilds. All ranks must still enter the same collectives.
    if (ctx.mpi_rank == 0) {
        f.span(kAtom_bond_type)(0, 0) = 1;
        f.rebuild_tag_index(0, 2);
    }
    EXPECT_THROW(bond.launch({ctx, f, 0, 0}), std::invalid_argument);
    bond.destroy({ctx, f});
}
