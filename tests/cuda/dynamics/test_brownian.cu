/// @file tests/cuda/dynamics/test_brownian.cu
/// @brief Device unit tests of `cuda::md::Brownian` (src/cuda/dynamics/brownian.cu):
///        the tagged Philox noise of the overdamped step. The host-side
///        checks (constructor, bindings, the build without a kernel) are in
///        test_brownian.cpp; the per-coordinate step in test_brownian_step.cpp.
#include <gtest/gtest.h>

#include "atomiverse/cuda/dynamics/brownian.cuh"
#include "cuda/dynamics/noise_helpers.h"

TEST(Brownian, LaunchNoiseFollowsFullWidthTagNotRowOrder) {
    atv_test::dynamics::expect_noise_independent_of_row_order(
        /*langevin=*/false);
}

TEST(Brownian,
     LaunchNoiseIsUnitNormalAndIndependentAcrossAxesStepsSeedsAndTags) {
    atv_test::dynamics::expect_unit_normal_independent_noise(
        /*langevin=*/false);
}
