#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_local_density.h"
#include "mpi/world_size.h"
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;

TEST(PairLocalDensity, RequiresFullFrameRejectsPartitioningOnTwoRanks)
{
    ASSERT_TRUE(atv_test::world_size_is({2}));
    // Opposite octants put one atom on each rank for any split axis.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = 7 + i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 3 + 12 * i;
        frame.span(kAtom_y)[i] = 4 + 12 * i;
        frame.span(kAtom_z)[i] = 5 + 12 * i;
    }
    const cpu::Frame original = frame;
    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{0.001});
    sim.set_neighbor(cpu::NeighborList<>{4, 0.3});
    sim.set_evaluator(cpu::PairLocalDensity({{1, 4, {0}, {0}, 0, 1, {0, 1}}}));
    sim.build();

    EXPECT_THROW(sim.run(frame, 0), std::runtime_error);
    ASSERT_EQ(frame.nlocal(), original.nlocal());
    EXPECT_EQ(frame.nghost(), original.nghost());
    for (int i = 0; i < original.nlocal(); ++i)
    {
        EXPECT_EQ(frame.span(kAtom_tag)[i], original.span(kAtom_tag)[i]);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(frame.span(key)[i], original.span(key)[i]);
    }
}
} // namespace
