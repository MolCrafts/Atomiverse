#include "atomiverse/cpu/electrodes/internal/gaussian_ewald_2d.h"
#include <cmath>
#include <gtest/gtest.h>

using ATV::cpu::electrodes::internal::GaussianEwald2D;

TEST(GaussianEwald2D, PairRejectsCoincidentPointImages) {
    GaussianEwald2D kernel(6, 7, .5, 10, 1e-18, 1);
    EXPECT_THROW(kernel.pair({6, 0, 0}, {}, 0, 0, false),
                 std::invalid_argument);
}
TEST(GaussianEwald2D, PairHasRegularGaussianLimitAndNoNormalImages) {
    GaussianEwald2D kernel(6, 7, .5, 10, 1e-18, 1);
    auto p = kernel.pair({}, {}, 1, 0, false);
    auto near = kernel.pair({1e-10, 0, 0}, {}, 1, 0, false);
    EXPECT_NEAR(p.value, near.value, 1e-14);
    EXPECT_NEAR(near.force[0], 0, 1e-10);
    auto far = kernel.pair({0, 0, 200}, {}, 1, 0, false);
    EXPECT_NEAR(far.force[2], 2 * std::acos(-1.) / 42, 1e-14);
}
