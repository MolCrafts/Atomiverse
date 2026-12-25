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

TEST(LBFGS, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange) {
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_nonfinite_force_rejected(lbfgs);
}

TEST(LBFGS, LaunchReportsNoEnergyDifferenceOnFirstMeasurement) {
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_first_measurement_has_no_energy_difference(lbfgs);
}

// Every trial uphill: the search fails along the quasi-Newton direction,
// retries steepest descent once, fails again, and stops.
TEST(LBFGS, LaunchRecoversThenStopsAtOriginWhenLineSearchFails) {
    cpu::minimizer::LBFGS lbfgs;
    opt_test::expect_failed_line_search_stops_at_origin(
        lbfgs, "lbfgs_line_search_failed");
    EXPECT_EQ(lbfgs.line_search_recoveries(), 1);
}

TEST(LBFGS, LaunchConvergesOnHarmonicWellWithoutRecovery) {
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

TEST(LBFGS, LaunchLeavesAcceptedTrialForcesForReuse) {
    const opt_test::ReuseRun reuse =
        opt_test::expect_accepted_trial_forces_reused<cpu::minimizer::LBFGS>();
    EXPECT_EQ(reuse.initial, 1);
}

TEST(LBFGS, LaunchWithFixedStepEvaluatesNoTrial) {
    cpu::minimizer::LBFGS fixed;
    fixed.line_search(cpu::minimizer::LineSearchMode::Fixed);
    const opt_test::ReuseRun run =
        opt_test::run_on_counting_well(std::move(fixed), true, false);
    EXPECT_EQ(run.trials, 0);
    EXPECT_EQ(run.committed, opt_test::kReuseIterations);
}

TEST(LBFGS, LaunchProjectsFixedRowsAndNormalizesByMobileCount) {
    opt_test::expect_projected_step<cpu::minimizer::LBFGS>();
}

TEST(LBFGS, LaunchRestoresFixedReactionsAfterRejectedTrials) {
    opt_test::expect_fixed_rollback<cpu::minimizer::LBFGS>();
}
