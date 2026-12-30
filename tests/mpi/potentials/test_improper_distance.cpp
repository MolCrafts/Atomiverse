#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_distance.h"
#include "mpi/world_size.h"
#include <gtest/gtest.h>
#include <mpi.h>
#include <stdexcept>

TEST(ImproperDistance, LaunchRejectsOneOwnersCollinearPlaneOnTwoRanks)
{
    using namespace ATV;
    ASSERT_TRUE(atv_test::world_size_is({2}));
    cpu::Context ctx;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.mpi_size);
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    ctx.md.dd = &dd;

    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(12);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_tag)[i] = 4 * ctx.mpi_rank + i + 1;
        frame.span(kAtom_x)[i] = i == 2 ? 1 : 0;
        frame.span(kAtom_y)[i] = i == 3 ? 1 : 0;
        frame.span(kAtom_z)[i] = i == 0 ? 1 : 0;
    }
    frame.rebuild_tag_index(0, 4);
    dd.tag_to_local = frame.meta.get(cpu::kTagIndex);
    if (ctx.mpi_rank == 0)
        frame.add_improper(1, 2, 3, 4, 0);

    cpu::ImproperDistance term({1}, {0});
    term.build({ctx, frame});
    // A is one unit above the xy plane. Rank one owns no tuples.
    frame.meta.get(kEnergyImproper) = 0;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyImproper), ctx.mpi_rank == 0 ? 1 : 0);

    frame.span(kAtom_x)[3] = 2;
    frame.span(kAtom_y)[3] = 0;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0, false, false}), std::runtime_error);
    term.destroy({ctx, frame});
}
