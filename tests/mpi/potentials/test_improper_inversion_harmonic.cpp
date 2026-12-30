#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"
#include "mpi/world_size.h"
#include <gtest/gtest.h>
#include <mpi.h>
#include <stdexcept>

using namespace ATV;

TEST(ImproperInversionHarmonic, LaunchRejectsOneOwnersSingularGeometryOnTwoRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2}));
    cpu::md::mpi::DomainDecomposition dd;
    dd.cart_comm = MPI_COMM_WORLD;
    cpu::Context ctx;
    MPI_Comm_size(dd.cart_comm, &ctx.mpi_size);
    MPI_Comm_rank(dd.cart_comm, &ctx.mpi_rank);
    ctx.md.dd = &dd;

    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(12);
    if (ctx.mpi_rank == 0)
    {
        frame.rebuild_tag_index(0, 4);
        dd.tag_to_local = frame.meta.get(cpu::kTagIndex);
        frame.add_improper(0, 1, 2, 3, 0);
        frame.span(kAtom_x)[1] = 1;
        frame.span(kAtom_x)[2] = 2;
        frame.span(kAtom_y)[3] = 1;
    }

    cpu::ImproperInversionHarmonic term{{1}, {0}};
    term.build({ctx, frame});
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
    // A third, non-collinear spoke in the plane restores zero energy on both ranks.
    frame.span(kAtom_y)[2] = 1;
    EXPECT_NO_THROW(term.launch({ctx, frame, 0, 1}));
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 0);
    term.destroy({ctx, frame});
}
