/// @file tests/mpi/observe/test_classical_polarization.cpp
/// @brief Multi-rank test of `cpu::md::ClassicalPolarization`: spatial ranks
///        reduce their owned dipole moments; a complete replica does not.
///
/// Needs >= 2 ranks; skips at N=1. Serial behaviour lives in
/// tests/cpu/observe/test_classical_polarization.cpp.

#include <gtest/gtest.h>

#include <mpi.h>

#include "mpi/world_size.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/classical_polarization.h"

using namespace ATV;

TEST(ClassicalPolarization,
     LaunchReducesOwnedMomentsOnlyOverSpatialRanksOnTwoRanks) {
    int world = 0, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    ASSERT_TRUE(atv_test::world_size_is({2}));
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_charge)[0] = 1.0;
    frame.span(kAtom_x)[0] = rank + 1.0;
    cpu::Context context;
    context.mpi_size = world;
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    context.md.dd = &dd;
    cpu::md::ClassicalPolarization polarization;
    polarization.launch({context, frame, 0, 0});
    EXPECT_DOUBLE_EQ(polarization.Px(), world * (world + 1.0) / 2000.0);
    // A complete replica is not a spatial shard, despite having MPI peers.
    context.md.dd = nullptr;
    polarization.launch({context, frame, 0, 0});
    EXPECT_DOUBLE_EQ(polarization.Px(), (rank + 1.0) / 1000.0);
}
