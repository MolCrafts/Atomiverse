#include "../../../src/cpu/semiempirical/gfn1_symmetry.h"
#include <gtest/gtest.h>

namespace
{
using ATV::cpu::semiempirical::internal::Gfn1Symmetry;

TEST(Gfn1Symmetry, MatchesRequiresAnExactInverse)
{
    const Gfn1Symmetry symmetry{{0, 0, 1}};
    const double x[] = {1, -2, 1};
    const double y[] = {-1, 2, 1};
    const double offset[] = {-1, 2, 1.000000000000001};
    EXPECT_EQ(symmetry.matches(x, y), (1u << 3) | (1u << 7));
    EXPECT_EQ(symmetry.matches(x, offset), 0u);
}

TEST(Gfn1Symmetry, ProjectRemovesOnlyRoundoffOddUnderSiteSymmetry)
{
    const Gfn1Symmetry symmetry{{0, 0, 0}};
    const double x[] = {0, 0, 1};
    double gradient[] = {1e-16, -1e-5, 1e-16};
    symmetry.project((1u << 3) | (1u << 4), x, gradient);
    EXPECT_EQ(gradient[0], 0);
    EXPECT_EQ(gradient[1], -1e-5);
    EXPECT_EQ(gradient[2], 1e-16);
}
} // namespace
