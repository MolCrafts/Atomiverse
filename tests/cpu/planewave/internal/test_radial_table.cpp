/// @file tests/cpu/planewave/internal/test_radial_table.cpp
/// @brief Unit tests of cpu/planewave/internal/radial_table.h: the QE-style
///        uniform-q, four-point Lagrange radial table.
#include "atomiverse/cpu/planewave/internal/radial_table.h"

#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

using namespace ATV;
using namespace ATV::cpu::pw::internal;

TEST(RadialTable, OperatorReproducesCubicsExactly)
{
    // A four-point Lagrange interpolant is exact for cubic polynomials.
    RadialTable table([](AccReal q) { return 1 - 2 * q + .5 * q * q - .25 * q * q * q; });
    for (AccReal q : {0., .004, .0137, 1., 2.71828, 9.9999})
    {
        SCOPED_TRACE(q);
        EXPECT_NEAR(table(q), 1 - 2 * q + .5 * q * q - .25 * q * q * q, 1e-12 * (1 + q * q * q));
    }
}

TEST(RadialTable, OperatorReturnsNodeValueAtZero)
{
    int calls = 0;
    RadialTable table([&calls](AccReal q) {
        ++calls;
        return std::exp(-q);
    });
    EXPECT_EQ(table(0), 1); // weights (1, 0, 0, 0)
    table(0);
    EXPECT_EQ(calls, 4); // nodes 0..3, each evaluated once
    EXPECT_EQ(table.evaluated(), 4u);
}

TEST(RadialTable, OperatorErrorScalesAsStepToTheFourth)
{
    // f(q) = cos(a q): error ≤ max|p(p−1)(p−2)(p−3)|/4! · dq⁴ · a⁴, and the
    // node polynomial peaks at 1 on [0, 1].
    constexpr AccReal a = 3;
    RadialTable table([](AccReal q) { return std::cos(a * q); });
    const AccReal bound = std::pow(kRadialTableStep * a, 4) / 24 + static_cast<AccReal>(1e-15);
    for (int i = 0; i < 1613; ++i)
    {
        const AccReal q = i * static_cast<AccReal>(.0031);
        EXPECT_LE(std::abs(table(q) - std::cos(a * q)), bound) << q;
    }
}

TEST(RadialTable, OperatorEvaluatesOnlyNodesNearRequests)
{
    int calls = 0;
    RadialTable table([&calls](AccReal q) {
        ++calls;
        return q;
    });
    for (int repeat = 0; repeat < 100; ++repeat)
        table(5.0005);
    EXPECT_EQ(calls, 4);
}

TEST(RadialTable, OperatorRejectsInvalidMomentum)
{
    RadialTable table([](AccReal q) { return q; });
    EXPECT_THROW(table(-1e-3), std::invalid_argument);
    EXPECT_THROW(table(std::nan("")), std::invalid_argument);
    EXPECT_THROW(table(INFINITY), std::invalid_argument);
}

TEST(RadialTable, SlopeIsTheDerivativeOfTheInterpolant)
{
    // Exact for cubics, and a central difference of operator() matches
    // slope() for a non-polynomial transform away from node boundaries.
    RadialTable cubic([](AccReal q) { return 1 - 2 * q + .5 * q * q - .25 * q * q * q; });
    for (AccReal q : {0., .004, 1., 2.71828})
        EXPECT_NEAR(cubic.slope(q), -2 + q - .75 * q * q, 1e-10 * (1 + q * q));
    RadialTable table([](AccReal q) { return std::exp(-q * q); });
    constexpr AccReal h = 1e-6;
    for (AccReal q : {.0137, .5049, 3.3333})
    {
        SCOPED_TRACE(q);
        EXPECT_NEAR(table.slope(q), (table(q + h) - table(q - h)) / (2 * h), 1e-8);
    }
    EXPECT_THROW(table.slope(-1e-3), std::invalid_argument);
}
