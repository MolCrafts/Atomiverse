/// @file tests/mpi/observe/test_potential_profile.cpp
/// @brief Planar electrostatics requires charge on every spatial rank.
#include <gtest/gtest.h>
#include <mpi.h>

#include "mpi/world_size.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/potential_profile.h"

using namespace ATV;

TEST(PotentialProfile, LaunchRejectsUnsetChargeOnOneOfTwoRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2}));
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_z)[0] = 2.5;
    frame.span(kAtom_charge)[0] = 1;
    if (rank == 0)
        frame.block("atoms").mark_unset("charge");

    cpu::Context context;
    context.mpi_size = 2;
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    context.md.dd = &dd;
    cpu::PotentialProfile profile(10, 0, 10);
    EXPECT_THROW(profile.launch({context, frame, 0, 0}), std::invalid_argument);

    frame.span(kAtom_charge)[0] = 1;
    profile.launch({context, frame, 0, 0});
    EXPECT_DOUBLE_EQ(profile.rho()[2], 0.02);
}
