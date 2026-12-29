#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/longrange/ewald_group_group.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace ATV::cpu
{
namespace
{
TEST(EwaldGroupGroup, ConstructorRejectsInvalidSplit)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    for (double bad : {0., -1., inf, nan})
    {
        EXPECT_THROW(EwaldGroupGroup(bad, 10), std::invalid_argument);
        EXPECT_THROW(EwaldGroupGroup(.3, bad), std::invalid_argument);
        EXPECT_THROW(EwaldGroupGroup(.3, 10, bad), std::invalid_argument);
    }
    EXPECT_THROW(EwaldGroupGroup(.3, 10, 1), std::invalid_argument);
}

TEST(EwaldGroupGroup, BuildRequiresOneProducerAndCoveringList)
{
    Evaluate missing;
    missing.set_observer(EwaldGroupGroup{.3, 10});
    EXPECT_THROW(missing.build(), std::runtime_error);
    Evaluate short_list;
    short_list.set_neighbor(NeighborList<>{9.9, .5});
    short_list.set_observer(EwaldGroupGroup{.3, 10});
    EXPECT_THROW(short_list.build(), std::runtime_error);
    Evaluate duplicate;
    duplicate.set_neighbor(NeighborList<>{10., .5});
    duplicate.set_observer(EwaldGroupGroup{.3, 10});
    duplicate.set_observer(EwaldGroupGroup{.4, 10});
    EXPECT_THROW(duplicate.build(), std::invalid_argument);
}

TEST(EwaldGroupGroup, LaunchCountsOverlapOnce)
{
    // LAMMPS 2025.7.22.4.0, units lj, coul/long 10, table 0, gewald .3,
    // kmax/ewald 10 10 10, compute A group/group B pair yes kspace yes
    // boundary yes. A=1,2,3 B=2,3,4,5. Atoms 1 and 5 meet across x.
    constexpr double xyz[][3] = {{.8, 2, 3},   {4, 3.3, 2.4},    {6.2, 5, 6.4},
                                 {11, 4.2, 8}, {23.1, 4.1, 5.6}, {17, 16, 19}};
    constexpr double q[] = {1., -.5, .75, -1.25, .5, -.5};
    constexpr int masks[] = {1, 3, 3, 2, 2, 0};
    Frame frame(6);
    frame.box = Box::orthorhombic(24, 24, 24);
    frame.block("atoms").insert(kAtomGroupMask.key,
                                ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 6; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        frame.span(kAtom_charge)[i] = q[i];
        frame.span(kAtomGroupMask)[i] = masks[i];
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    Evaluate sim;
    sim.set_units("lj");
    sim.set_neighbor(NeighborList<>{10., .5});
    sim.set_observer(EwaldGroupGroup{.3, 10, 5.389683775113719e-9, true, EwaldGroupGroup::Screening::as26});
    sim.build();
    sim.run(frame);
    constexpr double energy = -0.1305995755016925;
    constexpr MetaF64x3 force{0.07340989886027086, -0.013220277891730163, -0.023005980859687268};
    EXPECT_NEAR(frame.meta.get(kEwaldGroupEnergy), energy, 1e-8 * std::abs(energy));
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(frame.meta.get(kEwaldGroupForce)[d], force[d], 1e-8 * std::abs(force[d]));
    EXPECT_EQ(frame.meta.get(kEnergy), 0.);
}
} // namespace
} // namespace ATV::cpu
