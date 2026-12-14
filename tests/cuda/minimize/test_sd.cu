/// @file tests/cuda/minimize/test_sd.cu
/// @brief Unit tests of `cuda::minimizer::SteepestDescent`
///        (cuda/minimize/sd.cuh): the step wraps with image bookkeeping.
#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "cuda/minimize/image_flag_helpers.h"

using namespace ATV;

TEST(SteepestDescent, LaunchWrapsAtomAndCountsImageCrossing) {
    // Δx = α F / m · force_to_accel = 0.2 Å.
    atv_test::minimize::expect_step_counts_crossing(
        ATV::cuda::minimizer::SteepestDescent(
            0.2 / units::UnitSystem::lj().velocity_impulse.scale()),
        0.2);
}

TEST(SteepestDescent, LaunchIsGraphCapturableWithoutHostReadback) {
    atv_test::minimize::expect_capturable(
        ATV::cuda::minimizer::SteepestDescent{0.1});
}

TEST(SteepestDescent, LaunchIsNoOpAfterLoopLatched) {
    atv_test::minimize::expect_frozen(
        ATV::cuda::minimizer::SteepestDescent{0.1});
}
