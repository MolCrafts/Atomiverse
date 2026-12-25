/// @file tests/cpu/minimize/test_fire.cpp
/// @brief Unit tests of `cpu::minimizer::FIRE` (cpu/minimize/fire.h): the
///        guards and published metrics of `launch()`.
///
/// The checks shared with the other optimizers are written once in
/// `optimizer_test_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/fire.h"

#include "cpu/minimize/optimizer_test_helpers.h"

using namespace ATV;

namespace opt_test = atv_test::minimize;

TEST(FIRE, LaunchRejectsNonfiniteForceBeforeCoordinatesOrMetricsChange) {
    cpu::minimizer::FIRE fire;
    opt_test::expect_nonfinite_force_rejected(fire);
}

TEST(FIRE, LaunchReportsNoEnergyDifferenceOnFirstMeasurement) {
    cpu::minimizer::FIRE fire;
    opt_test::expect_first_measurement_has_no_energy_difference(fire);
}

TEST(FIRE, LaunchProjectsFixedRowsAndNormalizesByMobileCount) {
    opt_test::expect_projected_step<cpu::minimizer::FIRE>();
}
