#include "atomiverse/cpu/gpw/internal/product_collint.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::gpw;

TEST(ProductCollint, GaussianTailRadiusSelectsOuterRootAboveSmallPrefactor)
{
    // r² exp(-r²/16) peaks at r=4. Its outer crossing here is r=8.
    EXPECT_NEAR(internal::gaussian_tail_radius(1, 1. / 16, 2, 64 * std::exp(-4.)), 8, 1e-12);
    EXPECT_EQ(internal::gaussian_tail_radius(1, 1. / 16, 2, 6), 0);
}

TEST(ProductCollint, ShellProductRadiusIncludesDisplacedPolynomialTerms)
{
    GridProduct p;
    p.k = 1;
    p.p = 1;
    p.ra[0] = -4;
    p.rb[0] = 4;
    // (r+4)^2 has envelope coefficients 16, 8, 1. At r=2 the
    // constant and linear terms reach the threshold together.
    EXPECT_NEAR(internal::shell_product_radius(p, 1, 1, 16 * std::exp(-4.)), 2, 1e-12);
}

TEST(ProductCollint, CollintCollocateGroupRetainsWidePeriodicWindows)
{
    UniformGrid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = d == 2 ? 32 : 4;
        grid.L[d] = d == 2 ? 4 : 16;
    }
    GridProduct p;
    p.p = 1;
    p.k = 1;
    std::vector<double> rho(grid.npts());
    const double weight = 1;
    // A window wider than 128 fine-axis spacings includes four wraps.
    internal::collint_collocate_group(grid, &p, &weight, 1, 1, 1e-7, rho.data(), 16.25);
    EXPECT_NEAR(rho[0], 1 + 2 * std::exp(-16.), 1e-13);
}

TEST(ProductCollint, CollintGroupsAgreeWithDirectSumsForEveryPowerOfZ)
{
    // The sphere crosses a face of the cell, so the runs along z have every
    // length from one point to a few batches.
    UniformGrid grid;
    for (int d = 0; d < 3; ++d)
    {
        grid.n[d] = d == 2 ? 36 : 5;
        grid.L[d] = d == 2 ? 12 : 10;
    }
    for (int power = 0; power <= 12; ++power)
    {
        GridProduct p;
        p.p = 1.1;
        p.k = 1;
        p.lb[2] = power;
        for (int d = 0; d < 3; ++d)
            p.pc[d] = p.ra[d] = p.rb[d] = 1.3;
        std::vector<double> rho(grid.npts());
        std::vector<double> v(grid.npts());
        const double weight = 0.7;
        internal::collint_collocate_group(grid, &p, &weight, 1, 1, 1e-14, rho.data(), 6);
        double expected = 0;
        double largest = 0;
        for (long g = 0; g < grid.npts(); ++g)
        {
            double r[3];
            grid.point(g, r);
            double shape = 0;
            for (int image = 0; image < 27; ++image)
            {
                const int cell[3] = {image / 9 - 1, image / 3 % 3 - 1, image % 3 - 1};
                const double x = r[0] - 1.3 + cell[0] * grid.L[0];
                const double y = r[1] - 1.3 + cell[1] * grid.L[1];
                const double z = r[2] - 1.3 + cell[2] * grid.L[2];
                shape += std::pow(z, power) * std::exp(-1.1 * (x * x + y * y + z * z));
            }
            largest = std::max(largest, std::abs(shape));
            EXPECT_NEAR(rho[g], weight * shape, 1e-7) << power;
            v[g] = std::cos(0.3 * static_cast<double>(g));
            expected += v[g] * shape;
        }
        double integral = 0;
        internal::collint_integrate_group(grid, &p, 1, 1, 1e-14, v.data(), &integral, 6);
        EXPECT_NEAR(integral, expected, 1e-6 + 1e-12 * largest) << power;
    }
}

TEST(ProductCollint, CollintCollocateGroupClipsIsolatedAngularProducts)
{
    UniformGrid grid;
    GridProduct p;
    p.periodic = false;
    p.p = p.k = 1;
    p.la[1] = 1;
    for (double offset : {0.1, 1.9})
    {
        for (int d = 0; d < 3; ++d)
        {
            grid.n[d] = 4;
            grid.L[d] = 2;
            grid.origin[d] = d - 3.;
            p.pc[d] = p.ra[d] = p.rb[d] = grid.origin[d] + offset;
        }
        for (bool indexed : {false, true})
        {
            std::vector<double> rho(64);
            std::vector<double> v(64);
            double w = 1;
            double integral = 0;
            double expected = 0;
            int idx = 0;
            if (indexed)
            {
                internal::collint_collocate_group_idx(grid, &p, &idx, &w, 1, 1, 1e-12, rho.data());
            }
            else
            {
                internal::collint_collocate_group(grid, &p, &w, 1, 1, 1e-12, rho.data(), 6);
            }
            for (int i = 0; i < 64; ++i)
            {
                const int plane = i / 16;
                double x = plane * .5 - offset;
                double y = i / 4 % 4 * .5 - offset;
                double z = i % 4 * .5 - offset;
                double shape = y * std::exp(-x * x - y * y - z * z);
                EXPECT_NEAR(rho[i], shape, 1e-12);
                v[i] = .01 * i;
                expected += v[i] * shape;
            }
            internal::collint_integrate_group(grid, &p, 1, 1, 1e-12, v.data(), &integral, indexed ? -1 : 6);
            EXPECT_NEAR(integral * grid.weight(), expected * grid.weight(), 1e-12);
        }
    }
}
} // namespace
