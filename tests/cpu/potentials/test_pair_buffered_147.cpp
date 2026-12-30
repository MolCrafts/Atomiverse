#include "atomiverse/cpu/potentials/pair_buffered_147.h"
#include "cpu/neighbor/all_pairs_list.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;

TEST(PairBuffered147, ConstructorRejectsInvalidInputs)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((cpu::PairBuffered147{{}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, nan}}}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1, 1.01}}}, 9, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1}}}, 9, 0}), std::invalid_argument);
    EXPECT_THROW((cpu::PairBuffered147{{{0, {3, 1}}}, 9, 1, 9}), std::invalid_argument);
}

TEST(PairBuffered147, NeighborCutoffPadsBothReducedEndpoints)
{
    cpu::PairBuffered147 pair{{{0, {2, 1, 0}}, {1, {3, 1, .75}}, {2, {4, 1, 1}}}, 9, 2};
    EXPECT_DOUBLE_EQ(pair.neighbor_cutoff(), 10);
}

TEST(PairBuffered147, LaunchSplitsOnlySiteForcesOutsideAtomicCutoff)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = 7 + i * 3;
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_x)[i] = i == 2 ? 3.5 : i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_fx)[i] = 1;
    }
    f.rebuild_tag_index(0, 3);
    f.add_bond(10, 7, 0);
    f.build_special_list();
    cpu::PairBuffered147 pair{{{0, {3, 2, .5}}, {1, {3, 0}}, {2, {3, 2}}}, 3.4, 1};
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(3);
    ctx.md.pair_list = &list;
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergyPair), -2, 1e-13);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    pair.launch({ctx, f});
    // Halgren (1992) at r=R: U=-epsilon and U'=7 epsilon/R (1/1.07 - 1/1.12).
    const double force = 14. / 3 * (1 / 1.07 - 1 / 1.12);
    EXPECT_NEAR(f.meta.get(kEnergy), -4, 1e-13);
    EXPECT_NEAR(f.meta.get(kStress)[0], -3 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1 + .5 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 1 + .5 * force, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fx)[2], 1 - force, 1e-13);
}

TEST(PairBuffered147, LaunchRequiresPaddedHalfList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    cpu::PairBuffered147 pair{{{0, {3, 2, .5}}}, 4, 1};
    pair.build({ctx, f});
    EXPECT_THROW(pair.launch({ctx, f}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 4.99;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, f}), std::runtime_error);
}
