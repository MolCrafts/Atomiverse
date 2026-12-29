#include "atomiverse/cpu/semiempirical/internal/dftb3_damped_gamma.h"
#include <gtest/gtest.h>

using namespace ATV::cpu::semiempirical::internal;

TEST(DampedGamma, ConstructorMatchesDirectedAndMixedDerivatives)
{
    constexpr double r = 2.3;
    constexpr double h = 1e-4;
    for (bool damp : {false, true})
    {
        for (double a : {0.4195, 0.4954})
        {
            const double b = 0.4954;
            const DampedGamma g(r, a, b, damp);
            const DampedGamma plus(r + h, a, b, damp);
            const DampedGamma minus(r - h, a, b, damp);
            EXPECT_NEAR(g.radial, (plus.value - minus.value) / (2 * h), 1e-8);
            EXPECT_NEAR(g.ur, (plus.u - minus.u) / (2 * h), 1e-8);
            if (a != b)
            {
                EXPECT_NEAR(
                    g.u, (DampedGamma(r, a + h, b, damp).value - DampedGamma(r, a - h, b, damp).value) / (2 * h), 1e-7);
            }
            else if (!damp)
            {
                EXPECT_NEAR(g.u,
                            (dftb_gamma::gamma_au(r, a + h, b + h) - dftb_gamma::gamma_au(r, a - h, b - h)) / (2 * h),
                            1e-7);
            }
            if (damp)
            {
                EXPECT_GT(g.value, dftb_gamma::gamma_au(r, a, b));
            }
            else
            {
                EXPECT_DOUBLE_EQ(g.value, dftb_gamma::gamma_au(r, a, b));
            }
        }
    }
}
