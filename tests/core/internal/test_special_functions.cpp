/// @file tests/core/internal/test_special_functions.cpp
/// @brief Unit tests of core/internal/special_functions.h.

#include "atomiverse/core/internal/special_functions.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

using ATV::detail::exponential_integral_e1;
using ATV::detail::GaussLegendre;
using ATV::detail::spherical_bessel;

TEST(GaussLegendre, IntegratesPolynomialsOfDegreeTwoNMinusOne)
{
    for (const int n : {1, 2, 5, 12, 128})
    {
        const GaussLegendre rule(n);
        for (int degree = 0; degree < 2 * n; ++degree)
        {
            double sum = 0;
            for (std::size_t i = 0; i < rule.x.size(); ++i)
            {
                sum += rule.w[i] * std::pow(rule.x[i], degree);
            }
            EXPECT_NEAR(sum, degree % 2 == 0 ? 2.0 / (degree + 1) : 0.0, 2e-14) << n << ' ' << degree;
        }
        for (std::size_t i = 1; i < rule.x.size(); ++i)
        {
            EXPECT_LT(rule.x[i - 1], rule.x[i]);
        }
    }
}

// Reference values: ascending series in 120-digit decimal arithmetic.
TEST(SphericalBessel, MatchesHighPrecisionSeriesOnBothBranches)
{
    struct Pin
    {
        int l;
        double x, value;
    };
    for (const auto& [l, x, value] :
         {Pin{0, 0.25, 0.98961583701809175}, Pin{0, 7.5, 0.12506666356996518}, Pin{1, 2.0, 0.4353977749799916},
          Pin{1, 2.25, 0.43288174775586846}, Pin{3, 0.01, 9.523756613876863e-09}, Pin{3, 4.0, 0.22924385795503024},
          Pin{3, 4.25, 0.2383527747836269}, Pin{6, 1.5, 7.8174009661526584e-05}, Pin{6, 7.0, 0.13789466948749549},
          Pin{6, 7.25, 0.14546754403118223}, Pin{6, 60.0, 0.01024904325278821}})
    {
        EXPECT_NEAR(spherical_bessel(l, x), value, 1e-14 * value) << l << ' ' << x;
    }
}

TEST(SphericalBessel, HasTheLimitAtZero)
{
    EXPECT_EQ(spherical_bessel(0, 0.0), 1.0);
    EXPECT_EQ(spherical_bessel(4, 0.0), 0.0);
}

TEST(ExponentialIntegralE1, MatchesHighPrecisionSeriesOnBothBranches)
{
    struct Pin
    {
        double x, value;
    };
    for (const auto& [x, value] :
         {Pin{1e-3, 6.331539364136149}, Pin{0.5, 0.55977359477616084}, Pin{1.0, 0.21938393439552029},
          Pin{1.0625, 0.19775721477550093}, Pin{4.0, 0.0037793524098489067}, Pin{40.0, 1.036773261451657e-19}})
    {
        EXPECT_NEAR(exponential_integral_e1(x), value, 1e-14 * value) << x;
    }
    EXPECT_EQ(exponential_integral_e1(800.0), 0.0);
}
