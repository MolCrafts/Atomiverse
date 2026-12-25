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

TEST(CG, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange) {
    cpu::minimizer::CG cg;
    opt_test::expect_nonfinite_force_rejected(cg);
}

TEST(CG, LaunchReportsNoEnergyDifferenceOnFirstMeasurement) {
    cpu::minimizer::CG cg;
    opt_test::expect_first_measurement_has_no_energy_difference(cg);
}

TEST(CG, LaunchStopsAtOriginWhenLineSearchFails) {
    cpu::minimizer::CG cg;
    opt_test::expect_failed_line_search_stops_at_origin(
        cg, "cg_line_search_failed");
}

TEST(CG, LaunchLeavesAcceptedTrialForcesForReuse) {
    opt_test::expect_accepted_trial_forces_reused<cpu::minimizer::CG>();
}

TEST(CG, LaunchProjectsFixedRowsAndNormalizesByMobileCount) {
    opt_test::expect_projected_step<cpu::minimizer::CG>();
}

TEST(CG, LaunchRestoresFixedReactionsAfterRejectedTrials) {
    opt_test::expect_fixed_rollback<cpu::minimizer::CG>();
}
