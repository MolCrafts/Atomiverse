#include "atomiverse/cpu/electrodes/internal/joint_radial.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
using ATV::cpu::electrodes::internal::JointRadial;
TEST(JointRadial, ConstructorRegularizesPointAndGaussianSelf)
{
    const JointRadial point(0, .5, 0, 0);
    const JointRadial gaussian(0, .5, 1, 0);
    EXPECT_DOUBLE_EQ(point.value, -std::numbers::inv_sqrtpi);
    EXPECT_DOUBLE_EQ(point.gradient, std::numbers::inv_sqrtpi / 6);
    EXPECT_DOUBLE_EQ(gaussian.value, std::numbers::inv_sqrtpi);
}
TEST(JointRadial, ConstructorDifferentiatesDampedHessian)
{
    constexpr double h = 1e-5;
    const JointRadial plus(2 + h, .3, 0, .05);
    const JointRadial minus(2 - h, .3, 0, .05);
    const JointRadial center(2, .3, 0, .05);
    EXPECT_NEAR(center.third, (plus.hessian - minus.hessian) / (4 * h), 1e-10);
    EXPECT_NEAR(center.hessian, (plus.gradient - minus.gradient) / (4 * h), 1e-10);
    EXPECT_NEAR(center.charge_gradient, (plus.value - minus.value) / (4 * h), 1e-10);
    EXPECT_NE(center.gradient, center.charge_gradient);
}
