#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include <gtest/gtest.h>

TEST(D3ZeroPair, RadialMatchesSlopeAcrossDampingRegion)
{
    const ATV::dispersion::internal::D3ZeroPair p{12, 49, 25};
    for (double r : {2., 5., 8., 20.})
    {
        const double h = 1e-5;
        auto value = [&](double x) { return p.radial(x * x, 1, .722).value; };
        const double slope = (value(r + h) - value(r - h)) / (2 * h * r);
        EXPECT_NEAR(p.radial(r * r, 1, .722).slope, slope, 1e-15);
    }
}
