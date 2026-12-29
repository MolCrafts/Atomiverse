/// @file tests/cpu/minimize/test_lbfgs.cpp
/// @brief Unit tests of `cpu::minimizer::LBFGS` (cpu/minimize/lbfgs.h): the
///        guards and published metrics of `launch()`, the recovery and stop
///        of a failed line search, and the hand-over of the accepted trial's
///        forces to the driver.
///
/// The checks shared with the other optimizers are written once in
/// `optimizer_test_helpers.h`.

#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/line_search.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

namespace opt_test = atv_test::minimize;

TEST(LBFGS, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange)
{
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_nonfinite_force_rejected(lbfgs);
}

TEST(LBFGS, LaunchReportsNoEnergyDifferenceOnFirstMeasurement)
{
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_first_measurement_has_no_energy_difference(lbfgs);
}

TEST(LBFGS, LaunchMeasuresRoundoffOriginTwiceThenSearches)
{
    cpu::Frame frame(1);
    frame.span(kAtom_x)[0] = 0x1p-49;
    cpu::Context context;
    ConvergenceMetrics metrics;
    IterationStatus status;
    context.loop.metrics = &metrics;
    context.loop.status = &status;
    // Constant unit offset, so the tiny harmonic energy rounds away.
    opt_test::HarmonicWell well{frame, true, 0};
    int trials = 0;
    context.opt.reeval_forces = [&](bool) {
        ++trials;
        well.evaluate();
    };
    cpu::minimizer::LBFGS lbfgs;
    lbfgs.build({context, frame});
    well.evaluate();
    for (int measurement = 1; measurement <= 2; ++measurement)
    {
        opt_test::optimizer_step(lbfgs, context, frame, well);
        EXPECT_EQ(trials, 0);
        EXPECT_EQ(frame.span(kAtom_x)[0], 0x1p-49);
        EXPECT_EQ(metrics.max_force, 0x1p-49);
        EXPECT_TRUE(metrics.has_displacement);
        EXPECT_EQ(metrics.max_displacement, 0);
        EXPECT_EQ(metrics.rms_displacement, 0);
        EXPECT_EQ(metrics.energy_change, measurement == 1 ? 1e30 : 0);
        EXPECT_FALSE(status.stop_requested);
        EXPECT_FALSE(status.converged);
    }
    opt_test::optimizer_step(lbfgs, context, frame, well);
    EXPECT_GT(trials, 0);
}

TEST(LBFGS, LaunchSearchesForResolvableDecreaseOrLargerForce)
{
    // Tiny but resolvable harmonic energy, nearby displacement with
    // unresolved energy, and ordinary force with a large energy offset.
    for (auto [x, offset] : {std::pair{0x1p-49, 0.0}, std::pair{1e-10, 1.0}, std::pair{0.1, 1e20}})
    {
        SCOPED_TRACE(x);
        cpu::Frame frame(1);
        frame.span(kAtom_x)[0] = x;
        cpu::Context context;
        opt_test::HarmonicWell well{frame};
        int evaluations = 0;
        context.opt.reeval_forces = [&](bool) {
            ++evaluations;
            well.evaluate();
            frame.meta.get(kEnergy) += offset;
        };
        cpu::minimizer::LBFGS lbfgs;
        lbfgs.build({context, frame});
        context.opt.reeval_forces(true); // Initial energy and forces.
        opt_test::optimizer_step(lbfgs, context, frame, well);
        EXPECT_GT(evaluations, 1);
    }
}

// Every trial uphill: the search fails along the quasi-Newton direction,
// retries steepest descent once, fails again, and stops.
TEST(LBFGS, LaunchRecoversThenStopsAtOriginWhenLineSearchFails)
{
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_failed_line_search_stops_at_origin(lbfgs, "lbfgs_line_search_failed");
    EXPECT_EQ(lbfgs.line_search_recoveries(), 1);
}

TEST(LBFGS, LaunchConvergesOnHarmonicWellWithoutRecovery)
{
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(50);
    frame.span(kAtom_x)[0] = 0.15;
    frame.span(kAtom_y)[0] = -0.1;
    cpu::Context context;
    ConvergenceMetrics metrics;
    IterationStatus status;
    context.loop.metrics = &metrics;
    context.loop.status = &status;
    opt_test::HarmonicWell well{frame};
    context.opt.reeval_forces = [&](bool) { well.evaluate(); };
    cpu::minimizer::LBFGS lbfgs;
    lbfgs.build({context, frame});
    well.evaluate();
    for (int s = 0; s < 6; ++s)
        opt_test::optimizer_step(lbfgs, context, frame, well);
    EXPECT_FALSE(status.stop_requested);
    EXPECT_EQ(lbfgs.line_search_recoveries(), 0);
    EXPECT_LT(metrics.max_force, 1e-8);
}

TEST(LBFGS, LaunchRetriesAlongForceAfterRejectedHistoryStep)
{
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_steepest_retry(lbfgs);
    EXPECT_EQ(lbfgs.line_search_recoveries(), 1);
}

TEST(LBFGS, LaunchLeavesAcceptedTrialForcesForReuse)
{
    const opt_test::ReuseRun reuse = opt_test::expect_accepted_trial_forces_reused<cpu::minimizer::LBFGS>();
    EXPECT_EQ(reuse.initial, 1);
}

TEST(LBFGS, LaunchWithFixedStepEvaluatesNoTrial)
{
    cpu::minimizer::LBFGS fixed;
    fixed.set_line_search(cpu::minimizer::LineSearchMode::Fixed);
    const opt_test::ReuseRun run = opt_test::run_on_counting_well(std::move(fixed), true, false);
    EXPECT_EQ(run.trials, 0);
    EXPECT_EQ(run.committed, opt_test::kReuseIterations);
}

TEST(LBFGS, LaunchProjectsFixedRowsAndNormalizesByMobileCount)
{
    opt_test::expect_projected_step<cpu::minimizer::LBFGS>();
}

TEST(LBFGS, LaunchRestoresFixedReactionsAfterRejectedTrials)
{
    opt_test::expect_fixed_rollback<cpu::minimizer::LBFGS>();
}

TEST(LBFGS, LaunchProjectsBeforeClippingAndMeasuresOnlyFreeAxes)
{
    cpu::minimizer::LBFGS optimizer;

    atv_test::minimize::expect_axis_step(optimizer, 0.05, true);
}

TEST(LBFGS, LaunchRestoresPartialLocksAndImagesAfterRejectedTrials)
{
    for (bool unset : {false, true})
        opt_test::expect_axis_rollback<cpu::minimizer::LBFGS>(false, unset);
}

TEST(LBFGS, LaunchRestoresPartialLocksAndImagesAfterThrowingTrial)
{
    for (bool unset : {false, true})
        opt_test::expect_axis_rollback<cpu::minimizer::LBFGS>(true, unset);
}
