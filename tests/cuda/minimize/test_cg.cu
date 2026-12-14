/// @file tests/cuda/minimize/test_cg.cu
/// @brief Unit tests of `cuda::minimizer::CG` (cuda/minimize/cg.cuh): the
///        step wraps with image bookkeeping.
#include <gtest/gtest.h>

#include "atomiverse/cuda/minimize/cg.cuh"
#include "cuda/minimize/image_flag_helpers.h"

using namespace ATV;

TEST(CG, LaunchWrapsAtomAndCountsImageCrossing) {
    // First CG step is steepest descent: Δx = α0 F = 0.2 Å.
    atv_test::minimize::expect_step_counts_crossing(
        ATV::cuda::minimizer::CG(0.2), 0.2);
}

TEST(CG, LaunchIsGraphCapturableWithoutHostReadback) {
    atv_test::minimize::expect_capturable(ATV::cuda::minimizer::CG{});
}

TEST(CG, LaunchIsNoOpAfterLoopLatched) {
    atv_test::minimize::expect_frozen(ATV::cuda::minimizer::CG{});
}
