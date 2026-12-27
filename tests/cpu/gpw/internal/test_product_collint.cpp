#include "atomiverse/cpu/gpw/internal/product_collint.h"

#include <cmath>

#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::gpw;

TEST(ProductCollint, GaussianTailRadiusSelectsOuterRootAboveSmallPrefactor) {
    // r² exp(-r²/16) peaks at r=4. Its outer crossing here is r=8.
    EXPECT_NEAR(
        internal::gaussian_tail_radius(1, 1. / 16, 2, 64 * std::exp(-4.)), 8,
        1e-12);
    EXPECT_EQ(internal::gaussian_tail_radius(1, 1. / 16, 2, 6), 0);
}

TEST(ProductCollint, ShellProductRadiusIncludesDisplacedPolynomialTerms) {
    GridProduct p;
    p.k = 1;
    p.p = 1;
    p.ra[0] = -4;
    p.rb[0] = 4;
    // (r+4)^2 has envelope coefficients 16, 8, 1. At r=2 the
    // constant and linear terms reach the threshold together.
    EXPECT_NEAR(internal::shell_product_radius(p, 1, 1, 16 * std::exp(-4.)), 2,
                1e-12);
}

TEST(ProductCollint, CollintCollocateGroupRetainsWidePeriodicWindows) {
    UniformGrid grid;
    for (int d = 0; d < 3; ++d) {
        grid.n[d] = d == 2 ? 32 : 4;
        grid.L[d] = d == 2 ? 4 : 16;
    }
    GridProduct p;
    p.p = 1;
    p.k = 1;
    std::vector<double> rho(grid.npts());
    const double weight = 1;
    // A window wider than 128 fine-axis spacings includes four wraps.
    internal::collint_collocate_group(grid, &p, &weight, 1, 1, 1e-7, rho.data(),
                                      16.25);
    EXPECT_NEAR(rho[0], 1 + 2 * std::exp(-16.), 1e-13);
}
} // namespace
