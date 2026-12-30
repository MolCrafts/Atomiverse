#include <gtest/gtest.h>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_solvation_windows.h"

namespace
{
using namespace ATV;
using cpu::PairSolvationWindows;

TEST(PairSolvationWindows, ConstructorRejectsInvalidTargets)
{
    EXPECT_THROW(PairSolvationWindows(1, 1, 1, 2, {}), std::invalid_argument);
    EXPECT_THROW(PairSolvationWindows(1, 1, 1, 2, {{1.1, 0}}), std::invalid_argument);
    EXPECT_THROW(PairSolvationWindows(1, 1, 1, 2, {{1, 0}}, {1, 1}, {1, .5}), std::invalid_argument);
}

TEST(PairSolvationWindows, ConstructorPreservesHamiltonianAndTargetOrder)
{
    const std::vector<std::array<double, 2>> targets{{0, .3}, {.7, 1}, {0, .3}};
    const std::array<double, 2> power{1.5, 3};
    const PairSolvationWindows pair(.75, 3.2, 2.8, 8, targets, {.4, .6}, power);
    EXPECT_EQ(pair.targets(), targets);
    EXPECT_DOUBLE_EQ(pair.epsilon(), .75);
    EXPECT_DOUBLE_EQ(pair.sigma(), 3.2);
    EXPECT_DOUBLE_EQ(pair.sigma_c(), 2.8);
    EXPECT_DOUBLE_EQ(pair.pair_cutoff(), 8);
    EXPECT_DOUBLE_EQ(pair.alpha()[0], .4);
    EXPECT_DOUBLE_EQ(pair.alpha()[1], .6);
    EXPECT_EQ(pair.power(), power);
}

TEST(PairSolvationWindows, ResultsRetainZeroAmplitudeDerivative)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 2; ++i)
    {
        frame.span(cpu::kAtomGroupMask)[i] = i + 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = i;
    }
    PairSolvationWindows pair(1, 1, 1, 2, {{0, 0}, {1, 1}});
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::NeighborList<>{2, .3});
    eval.set_evaluator_ref(pair);
    eval.build();
    eval.run(frame);
    // At r=sigma, t=2/3 at zero coupling and tc=1/64 at the cutoff.
    constexpr double shift = 4. * 63 / 4096;
    EXPECT_DOUBLE_EQ(pair.results()[0][2], 0.);
    EXPECT_NEAR(pair.results()[0][5], shift - 8. / 9, 1e-14);
    EXPECT_DOUBLE_EQ(pair.results()[1][2], shift);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0.);
    pair.set_source(1);
    EXPECT_THROW((void)pair.results(), std::logic_error);
    eval.run(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -24.);
}
} // namespace
