#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/f12_integrals.h"
#include <cmath>
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
TEST(F12Integrals, F12SeedsAtCoincidence)
{
    // At T=0 substitution w=1/x gives H_0=1-sqrt(pi)*a*erfcx(a).
    // Its negative zeta derivative is the Slater seed (rho=1).
    for (double a : {0.25, 1., 2., 5.})
    {
        F12Seeds seeds;
        f12_seeds(4, 1., 0., 2. * a, seeds);
        const double e = std::sqrt(units::pi) * std::exp(a * a) * std::erfc(a);
        EXPECT_NEAR(seeds[0].yukawa, 1. - a * e, 1e-14);
        EXPECT_NEAR(seeds[0].slater, (0.5 + a * a) * e - a, 1e-14);
    }
}

TEST(F12Integrals, F12SeedsApproachCoulombAndConstant)
{
    // zeta -> 0 at coincidence gives integral_0^1 x^(2m) dx and
    // the normalized overlap product, whose derivatives vanish.
    F12Seeds seeds;
    f12_seeds(4 * kMaxLOrbital, 2., 0., 1e-20, seeds);
    EXPECT_NEAR(seeds[0].slater, std::sqrt(units::pi / 8.), 1e-15);
    for (std::size_t m = 0; m < seeds.size(); ++m)
    {
        EXPECT_NEAR(seeds[m].yukawa, 1. / (2. * m + 1.), 1e-15);
        if (m)
        {
            EXPECT_NEAR(seeds[m].slater, 0., 1e-15);
        }
    }
}
} // namespace ATV::cpu::scf::internal
