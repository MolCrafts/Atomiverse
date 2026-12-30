#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using Bend = ATV::cpu::AngleCosineBuck6D;

using namespace ATV;

struct AngleCosineBuck6D : testing::Test
{
    cpu::Frame frame{3};
    cpu::PairList list;
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_x)[i] = i;
            frame.span(kAtom_y)[i] = 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = 0;
            frame.span(kAtom_fy)[i] = 0;
            frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
        list.cutoff = 4;
        list.inum = 3;
        list.ilist = {0, 1, 2};
        list.firstneigh = {0, 0, 0};
        list.numneigh = {0, 0, 1};
        list.neighbors = {0};
        list.total_pairs = 1;
        context.md.pair_list = &list;
    }
};

TEST_F(AngleCosineBuck6D, ConstructorRejectsInvalidTables)
{
    const Bend::TypePairs rows{{{0, 0}, {1, 2, 3, 4, 5}}};
    EXPECT_THROW(Bend({}, {}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {0}, {0}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, rows, -0.1), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {{{1, 0}, {1, 2, 3, 4, 5}}}), std::invalid_argument);
}

TEST_F(AngleCosineBuck6D, NeighborCutoffIncludesEveryType)
{
    const Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 2, 3, 4, 5}}, {{1, 0}, {1, 2, 3, 4, 7}}, {{1, 1}, {1, 2, 3, 4, 6}}});
    EXPECT_EQ(angle.neighbor_cutoff(), 7);
}

TEST_F(AngleCosineBuck6D, LaunchCountsRepeatedStraightAnglesAndReverseNeighbors)
{
    // At theta=pi, n=1 gives zero, n=10 gives 2K. Each endpoint term is exp(-2).
    frame.add_angle(0, 1, 2, 1);
    Bend angle({1, 3}, {1, 10}, {0, 0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    const double twice = 2 * std::exp(-2.);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 6);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], twice);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[0], 2 * twice);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[2], 0);
}

TEST_F(AngleCosineBuck6D, LaunchRefreshesCandidatesAndRetestsCutoff)
{
    Bend angle({0}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 2}}});
    angle.build({context, frame});
    auto energy = [&](const cpu::PairList& source) {
        context.md.pair_list = &source;
        frame.meta.get(kEnergy) = 0;
        angle.launch({context, frame, 0, 0, false, false});
        return frame.meta.get(kEnergy);
    };
    EXPECT_EQ(energy(list), 0);
    frame.span(kAtom_x)[2] = 2.125;
    EXPECT_EQ(energy(list), 0);
    frame.span(kAtom_x)[2] = 1.875;
    EXPECT_DOUBLE_EQ(energy(list), std::exp(-1.875));
    auto empty = list;
    empty.numneigh[2] = 0;
    empty.total_pairs = 0;
    EXPECT_EQ(energy(empty), 0);
    empty.numneigh[2] = 1;
    empty.total_pairs = 1;
    ++empty.version;
    EXPECT_DOUBLE_EQ(energy(empty), std::exp(-1.875));
}

TEST_F(AngleCosineBuck6D, LaunchKeepsTheMolecularEndpointImage)
{
    // Minimum-image legs -4,+4 imply r=8, though the closest pair image is at 2.
    frame.span(kAtom_x)[0] = 7;
    frame.span(kAtom_x)[2] = 5;
    Bend angle({0}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    angle.launch({context, frame});
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
}

TEST_F(AngleCosineBuck6D, LaunchRejectsMissingPartner)
{
    frame.span(kAtom_angle_atom)(1, 0) = 42;
    Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 1, 0, 0, 4}}});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame}), std::runtime_error);
}
} // namespace
