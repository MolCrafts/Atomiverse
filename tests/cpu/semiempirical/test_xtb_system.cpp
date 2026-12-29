/// @file tests/cpu/semiempirical/test_xtb_system.cpp
#include "../../../src/cpu/semiempirical/xtb_system.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV::cpu::semiempirical::internal;

TEST(ShellOverlap, ValueOrthonormalAtOneCenter)
{
    // Normalized exp(-r²/2) times Cartesian squares. The independent
    // coordinate moments of exp(-r²) are <x²> = 1/2 and <x⁴> = 3/4.
    basis::Shell shell;
    shell.l = 2;
    shell.prim = {{0.5, 2.0 * std::pow(std::numbers::pi, -0.75) / std::numbers::sqrt3}};
    const double zero[3]{};
    const ShellOverlap overlap(shell, shell, 0);
    for (int i = 0; i < 5; ++i)
    {
        for (int j = 0; j < 5; ++j)
        {
            double gradient[3];
            EXPECT_NEAR(overlap.value(i, j, zero, gradient), i == j ? 1. : 0., 1e-14);
            for (double component : gradient)
                EXPECT_EQ(component, 0.);
        }
    }
}

TEST(ShellOverlap, ValueAndGradientMatchDisplacedGaussianMoments)
{
    // For alpha = beta = 1/2 the product is centered at the midpoint.
    // With D=A-B=(x,y,z), factor out exp(-D²/4). Integrating each
    // axis independently gives s-dxy = xy/2, px-dxy = sqrt(2)y(2-x²)/4,
    // dxy-dxy = (1-x²/2)(1-y²/2). Below are the values and derivatives
    // including the derivative of the common exponential at (1,2,-1).
    const double d[] = {1., 2., -1.};
    const double reverse[] = {-1., -2., 1.};
    const double root = std::numbers::sqrt2;
    const double normal = std::pow(std::numbers::pi, -0.75);
    const double norm[] = {normal, root * normal, 2. * normal / std::numbers::sqrt3};
    const int index[] = {0, 0, 2};
    const double values[] = {1., 0.5 * root, -0.5};
    const double slopes[][3] = {{0.5, -0.5, 0.5}, {-1.25 * root, -0.25 * root, 0.25 * root}, {1.25, -0.5, -0.25}};
    const double factor = std::exp(-1.5);
    basis::Shell b;
    b.l = 2;
    b.prim = {{0.5, norm[2]}};
    for (int l = 0; l <= 2; ++l)
    {
        basis::Shell a;
        a.l = l;
        a.prim = {{0.5, norm[l]}};
        double da[3];
        double db[3];
        EXPECT_NEAR(ShellOverlap(a, b, 6.).value(index[l], 2, d, da), values[l] * factor, 1e-14);
        EXPECT_NEAR(ShellOverlap(b, a, 6.).value(2, index[l], reverse, db), values[l] * factor, 1e-14);
        for (int k = 0; k < 3; ++k)
        {
            EXPECT_NEAR(da[k], slopes[l][k] * factor, 1e-14);
            EXPECT_NEAR(db[k], -slopes[l][k] * factor, 1e-14);
        }
    }
}
} // namespace
