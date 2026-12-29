#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "cpu/neighbor/all_pairs_list.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;

TEST(PairLJSFDipoleSF, ConstructorDerivesCutoffsAndRejectsNonfiniteScale)
{
    cpu::PairLJSFDipoleSF pair({{0, 0, 1, 1, 4}}, 2);
    EXPECT_EQ(pair.cut_coul(), 2);
    EXPECT_EQ(pair.scale(), 1);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    EXPECT_THROW(cpu::PairLJSFDipoleSF({{0, 0, 1, 1}}, 2, 3, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST(PairLJSFDipoleSF, SetElectrostaticsUpdatesReachAndValidatesBeforeChangingIt)
{
    cpu::PairLJSFDipoleSF pair({{0, 0, 1, 1}}, 2);
    pair.set_electrostatics(1, 0, .5, 4);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    EXPECT_THROW(pair.set_electrostatics(0, 1, .5, 0), std::invalid_argument);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    pair.set_electrostatics(0, 1, .25, 3);
    EXPECT_EQ(pair.neighbor_cutoff(), 3);
}

TEST(PairLJSFDipoleSF, LaunchMixesCutoffsAndScalesBondedCrossTerms)
{
    cpu::Frame frame(2);
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &list;
    for (auto key : cpu::kPointMoments)
        frame.block("atoms").insert(key.key, cpu::kMomentColumn);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i;
        frame.span(kAtom_charge)[i] = i ? -1 : 1;
    }
    frame.span(kAtom_x)[1] = 2;
    frame.span(cpu::kPointMoments[1])[1] = 1;
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();
    cpu::PairLJSFDipoleSF pair({{0, 0, .25, .5, 3}, {1, 1, 4, 1.5, 5}}, 6);
    pair.set_electrostatics(1, 0, .5);
    pair.set_special_bonds(.25, 1, 1, .5, 1, 1);
    pair.build({ctx, frame});
    pair.launch({ctx, frame});
    // Mixed eps=sigma=1, L=C=4. The r² tangent uses g(4)=24(2/4^12-1/4^6)/16.
    constexpr double g = 1.5 * (2. / 16777216 - 1. / 4096);
    constexpr double lj = 1. / 4096 - 1. / 64 - (1. / 16777216 - 1. / 4096) - 1.5 * g;
    EXPECT_DOUBLE_EQ(frame.meta.get(kPointEnergies[0]), lj);
    // At t=1/2 the charge and mixed energy factors are 1/4 and 1/2.
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), lj - 1. / 32);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[1], -1. / 32);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -1. / 64);
    EXPECT_THROW(pair.set_electrostatics(0, 1, 0), std::logic_error);
}
} // namespace
