#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/pair_e3b.h"
#include "cpu/neighbor/all_pairs_list.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;

TEST(PairE3B, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW((cpu::PairE3B{1, 1, 2015}), std::invalid_argument);
    EXPECT_THROW((cpu::PairE3B{1, 2, 2008}), std::invalid_argument);
    EXPECT_THROW((cpu::PairE3B{1, 2, 1, 2, 3, 4, 1, 1, 2, 2, 3, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairE3B{1, 2, 1, 2, 3, 4, -1, 1, 1, 2, 3, 1}), std::invalid_argument);
    EXPECT_THROW((cpu::PairE3B{1, 2, 1, 2, 3, 4, 1, 1, 1, 2, 3, std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
}

TEST(PairE3B, NeighborCutoffCoversBothScreens)
{
    EXPECT_DOUBLE_EQ((cpu::PairE3B{1, 2, 2015}).neighbor_cutoff(), 6.166772);
    EXPECT_DOUBLE_EQ((cpu::PairE3B{1, 2, 1, 2, 3, 4, 1, 1, 1, 2, 5, 1}).neighbor_cutoff(), 5);
}

TEST(PairE3B, LaunchExcludesDimerAndRespectsEnergyOnly)
{
    // LAMMPS 2025-07-22 (2025.7.22.4.0), real, hybrid/overlay zero 6.166772 e3b 1,
    // pair_coeff * * e3b preset 2015 neigh 32, periodic 20 x 22 x 24, run 0.
    // OHH coordinates below unwrapped and translated by (-19.65,-7,-8).
    constexpr double xyz[6][3] = {{0, 0, 0},
                                  {.9572, 0, 0},
                                  {-.239987208409035, .926627206485995, 0},
                                  {2.8872, .37, -.259},
                                  {2.8872, .37, .6982},
                                  {1.960572793514005, .37, -.498987208409035}};
    cpu::Frame f(6);
    f.box = cpu::Box(Mat3::diagonal(20, 22, 24));
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i % 3 == 0 ? 1 : 2;
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.rebuild_tag_index(0, 6);
    auto list = atv_test::all_pairs_half(6);
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    ctx.md.pair_list = &list;
    cpu::PairE3B pair{1, 2, 2015};
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, false, false});
    constexpr double pe = .07099667520120836; // thermo pe
    EXPECT_NEAR(pair.two_body_energy(), pe, 1e-8 * pe);
    EXPECT_EQ(pair.donor_energy(), 0);
    EXPECT_EQ(pair.chain_energy(), 0);
    EXPECT_EQ(pair.acceptor_energy(), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
    pair.launch({ctx, f});
    EXPECT_NEAR(f.meta.get(kEnergyPair), 2 * pe, 2e-8 * pe);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -.34173986538390116, 3e-9); // gather_atoms f
    for (int i : {1, 2, 4, 5})
    {
        EXPECT_EQ(f.span(kAtom_fx)[i], 0);
        EXPECT_EQ(f.span(kAtom_fy)[i], 0);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
}

TEST(PairE3B, LaunchCountsEveryTripleBeyondCacheCapacity)
{
    // All contacts have unit weight. For each ordered triple of distinct
    // waters there are 1, 4, 2 products after symmetry factors (A,B,C).
    constexpr int n = 36;
    cpu::Frame f(3 * n);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 3 * n; ++i)
    {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i % 3 == 0 ? 0 : 1;
        const int water = i / 3;
        f.span(kAtom_x)[i] = .1 * water;
        f.span(kAtom_y)[i] = i % 3 == 1 ? .8 : 0;
        f.span(kAtom_z)[i] = i % 3 == 2 ? .8 : 0;
    }
    f.rebuild_tag_index(0, 3 * n);
    auto list = atv_test::all_pairs_half(3 * n);
    cpu::Context ctx;
    ctx.md.pair_list = &list;
    cpu::PairE3B pair{0, 1, 1, 1, 1, 1, 0, 0, 5, 6, 7, 1};
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0, false, false});
    constexpr int triples = n * (n - 1) * (n - 2);
    EXPECT_EQ(pair.two_body_energy(), n * (n - 1) / 2);
    EXPECT_EQ(pair.donor_energy(), triples);
    EXPECT_EQ(pair.chain_energy(), 4 * triples);
    EXPECT_EQ(pair.acceptor_energy(), 2 * triples);
}
