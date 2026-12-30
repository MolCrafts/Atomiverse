/// @file tests/cpu/minimize/test_cg.cpp
/// @brief Unit tests of `cpu::minimizer::CG` (cpu/minimize/cg.h): the guards
///        and published metrics of `launch()`, the stop of a failed line
///        search, and the hand-over of the accepted trial's forces to the
///        driver.
///
/// The checks shared with the other optimizers are written once in
/// `optimizer_test_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/cg.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

namespace opt_test = atv_test::minimize;

TEST(CG, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange)
{
    cpu::minimizer::CG cg;
    opt_test::expect_nonfinite_force_rejected(cg);
}

TEST(CG, LaunchReportsNoEnergyDifferenceOnFirstMeasurement)
{
    cpu::minimizer::CG cg;
    opt_test::expect_first_measurement_has_no_energy_difference(cg);
}

TEST(CG, LaunchStopsAtOriginWhenLineSearchFails)
{
    cpu::minimizer::CG cg;
    opt_test::expect_failed_line_search_stops_at_origin(cg, "cg_line_search_failed");
}

TEST(CG, LaunchRetriesAlongForceAfterRejectedHistoryStep)
{
    for (auto formula : {minimizer::CGFormula::PolakRibierePlus, minimizer::CGFormula::FletcherReeves})
    {
        cpu::minimizer::CG cg{0.01, formula};
        opt_test::expect_steepest_retry(cg);
    }
}

TEST(CG, LaunchLeavesAcceptedTrialForcesForReuse)
{
    opt_test::expect_accepted_trial_forces_reused<cpu::minimizer::CG>();
}

TEST(CG, LaunchProjectsFixedRowsAndNormalizesByMobileCount) { opt_test::expect_projected_step<cpu::minimizer::CG>(); }

TEST(CG, LaunchRestoresFixedReactionsAfterRejectedTrials) { opt_test::expect_fixed_rollback<cpu::minimizer::CG>(); }

namespace
{
void fixed_step(cpu::minimizer::CG& cg, cpu::Context& context, cpu::Frame& frame)
{
    for (auto phase : {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        cg.launch({context, frame, slot_of(phase), 0});
}
} // namespace

TEST(CG, LaunchDistinguishesFletcherReevesFromDefaultPolakRibierePlus)
{
    cpu::minimizer::CG fr(0.25, minimizer::CGFormula::FletcherReeves);
    cpu::minimizer::CG pr(0.25);
    for (auto* cg : {&fr, &pr})
    {
        cpu::Context context;
        cpu::Frame f(1);
        f.box = cpu::Box::cubic(10);
        cg->set_line_search(cpu::minimizer::LineSearchMode::Fixed);
        cg->build({context, f});
        f.span(kAtom_fx)[0] = -1;
        f.span(kAtom_fy)[0] = -1;
        f.span(kAtom_fz)[0] = -3;
        fixed_step(*cg, context, f);
        EXPECT_EQ(f.span(kAtom_x)[0], -0.25);
        EXPECT_EQ(f.span(kAtom_y)[0], -0.25);
        EXPECT_EQ(f.span(kAtom_z)[0], -0.75);
        f.span(kAtom_fx)[0] = -0.75;
        f.span(kAtom_fy)[0] = -0.5;
        f.span(kAtom_fz)[0] = -0.75;
        fixed_step(*cg, context, f);
        // Recover d1 from the second displacement. FR β = 1/8, PR+ β = 0.
        const double dx = 4 * (f.span(kAtom_x)[0] + 0.25);
        EXPECT_EQ(-dx - 0.75, cg == &fr ? 0.125 : 0);
        EXPECT_EQ(4 * (f.span(kAtom_y)[0] + 0.25), cg == &fr ? -0.625 : -0.5);
        EXPECT_EQ(4 * (f.span(kAtom_z)[0] + 0.75), cg == &fr ? -1.125 : -0.75);
    }
}

TEST(CG, LaunchRestartsFletcherReevesOnUphillDirection)
{
    cpu::Context context;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::minimizer::CG cg(3, minimizer::CGFormula::FletcherReeves);
    cg.build({context, f});
    f.span(kAtom_fx)[0] = -1;
    fixed_step(cg, context, f);
    f.span(kAtom_fx)[0] = 2;
    fixed_step(cg, context, f);
    EXPECT_EQ(f.span(kAtom_x)[0], 3); // -3 + 3 * (+2)
}

TEST(CG, LaunchRestartsFletcherReevesAtZeroSlope)
{
    cpu::Context context;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::minimizer::CG cg(0.25, minimizer::CGFormula::FletcherReeves);
    cg.build({context, f});
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = -3;
    fixed_step(cg, context, f);
    f.span(kAtom_fx)[0] = 11;
    f.span(kAtom_fy)[0] = -5;
    fixed_step(cg, context, f);
    EXPECT_EQ(f.span(kAtom_x)[0], 2);
    EXPECT_EQ(f.span(kAtom_y)[0], -2);
}

TEST(CG, LaunchDropsFletcherReevesHistoryAtZeroGradientAndRebuild)
{
    cpu::Context context;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::minimizer::CG cg(1, minimizer::CGFormula::FletcherReeves);
    cg.build({context, f});
    f.span(kAtom_fx)[0] = 1;
    fixed_step(cg, context, f);
    f.span(kAtom_fx)[0] = 0;
    fixed_step(cg, context, f);
    EXPECT_EQ(f.span(kAtom_x)[0], 1);
    f.span(kAtom_fx)[0] = 2;
    fixed_step(cg, context, f);
    EXPECT_EQ(f.span(kAtom_x)[0], 3);
    cg.destroy({context, f});
    cg.build({context, f});
    fixed_step(cg, context, f);
    EXPECT_EQ(f.span(kAtom_x)[0], 5);
}

TEST(CG, LaunchProjectsBeforeClippingAndMeasuresOnlyFreeAxes)
{
    cpu::minimizer::CG optimizer;

    atv_test::minimize::expect_axis_step(optimizer, 0.05, true);
}

TEST(CG, LaunchRestoresPartialLocksAndImagesAfterRejectedTrials)
{
    for (bool unset : {false, true})
        opt_test::expect_axis_rollback<cpu::minimizer::CG>(false, unset);
}

TEST(CG, LaunchRestoresPartialLocksAndImagesAfterThrowingTrial)
{
    for (bool unset : {false, true})
        opt_test::expect_axis_rollback<cpu::minimizer::CG>(true, unset);
}
