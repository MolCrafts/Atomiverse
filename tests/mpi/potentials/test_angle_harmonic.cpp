/// @file tests/mpi/potentials/test_angle_harmonic.cpp
/// @brief Multi-rank test of `cpu::AngleHarmonic`: distributed angle energy of chains
///        straddling the rank cuts equals an O(Σtuples) brute force. Runs at
///        N=1 and N=8.

#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "cpu/potentials/alkane_chain_helpers.h"
#include "mpi/potentials/bonded_bruteforce_helpers.h"

using namespace atv_test::potentials;

TEST(AngleHarmonic, ComputeMatchesBruteForceAcrossRankCutsOnOneOrEightRanks) {
    expect_bonded_term_matches_brute_force(
        cpu::AngleHarmonic{{angle_K_eV()}, {kAngleTheta0}}, ATV::kEnergyAngle,
        &BondedEnergies::angle, "angle");
}

TEST(AngleHarmonic, LaunchRejectsOneOwnersInvalidTopologyOnEightRanks) {
    ASSERT_TRUE(atv_test::world_size_is({8}));
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    cpu::Context ctx;
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.mpi_size);
    ctx.md.dd = &dd;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    auto frame = make_all_trans_alkane(3, 20);
    frame.span(ATV::kAtom_angle_type)(1, 0) = 1;
    cpu::AngleHarmonic angle({1}, {2});
    angle.build({ctx, frame});
    for (int count : {1, frame.meta.get(ATV::kAnglePerAtom) + 1}) {
        frame.span(ATV::kAtom_num_angle)[1] = rank == 0 ? count : 0;
        EXPECT_THROW(angle.launch({ctx, frame, 0, 0}), std::runtime_error);
    }
}
