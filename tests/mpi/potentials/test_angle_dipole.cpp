#include "atomiverse/cpu/potentials/angle_dipole.h"
#include "mpi/world_size.h"

using namespace ATV;

TEST(AngleDipole, LaunchRejectsOneOwnersInvalidAngleOnTwoRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2}));
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    cpu::Context ctx;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.mpi_size);
    ctx.md.dd = &dd;

    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(12);
    for (auto key : cpu::kPointMoments)
    {
        frame.block("atoms").insert(key.key, cpu::kMomentColumn);
        frame.span(key)[0] = 0;
    }
    frame.span(cpu::kPointMoments[1])[0] = 1;
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    frame.rebuild_tag_index(0, 3);
    dd.tag_to_local = frame.meta.get(cpu::kTagIndex);
    frame.add_angle(0, 1, 2, 1);
    const bool owner = ctx.mpi_rank == 0;
    frame.span(kAtom_num_angle)[1] = owner ? 1 : 0;
    cpu::AngleDipole angle({1}, {0});
    angle.build({ctx, frame});
    const cpu::LaunchContext step{ctx, frame, 0, 0, false, true};

    EXPECT_THROW(angle.launch(step), std::runtime_error);
    frame.span(kAtom_angle_type)(1, 0) = 0;
    frame.span(kAtom_num_angle)[1] = owner ? -1 : 0;
    EXPECT_THROW(angle.launch(step), std::runtime_error);
    frame.span(kAtom_num_angle)[1] = owner ? 1 : 0;
    frame.span(kAtom_angle_atom)(1, 1) = 0;
    EXPECT_THROW(angle.launch(step), std::runtime_error);
    frame.span(kAtom_angle_atom)(1, 1) = 2;
    EXPECT_NO_THROW(angle.launch(step));
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), owner ? 1.0 : 0.0);

    // The tuple is cached, but the moment can change every step.
    if (owner)
        frame.span(cpu::kPointMoments[1])[0] = 0;
    EXPECT_THROW(angle.launch(step), std::runtime_error);
}
