/// @file tests/core/planewave/internal/test_d3.cpp
/// @brief Unit tests of the periodic D3 kernels (core/planewave/internal/
///        d3.h): each analytic derivative against a central difference, and
///        the nearest-reference rule of the C6 interpolation. Suite `D3`
///        (free functions of the file).
#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/core/planewave/internal/d3.h"

using namespace ATV;
namespace d3 = ATV::pw::internal::d3;

namespace {
/// O–H reference table from the shared D3 data (O left, H right).
d3::D3Pair oxygen_hydrogen() {
    const dispersion::D3Params params;
    d3::D3Pair pair{};
    const auto& refs = params.c6ab[8][1];
    pair.count = int(refs.size());
    for (int ref = 0; ref < pair.count; ++ref) {
        pair.c6[ref] = refs[ref].c6;
        pair.left[ref] = refs[ref].cn_a;
        pair.right[ref] = refs[ref].cn_b;
    }
    return pair;
}
} // namespace

TEST(D3, CoordinationSlopeMatchesFiniteDifference) {
    constexpr double step = 1e-4;
    const auto term = d3::coordination(2.4, 6.0);
    const double upper = d3::coordination(2.4, 6.0 + step).weight;
    const double lower = d3::coordination(2.4, 6.0 - step).weight;
    // slope = (1/r) dw/dr = 2 dw/dr².
    EXPECT_NEAR(term.slope, 2 * (upper - lower) / (2 * step), 1e-6);
}

TEST(D3, InterpolateDifferentiatesBothCoordinationNumbers) {
    constexpr double step = 1e-5;
    const auto pair = oxygen_hydrogen();
    ASSERT_EQ(pair.count, 6); // three O x two H references
    const auto result = d3::interpolate(pair, 1.2, 0.6);
    auto value = [&](double left, double right) {
        return d3::interpolate(pair, left, right).value;
    };
    EXPECT_NEAR(result.first,
                (value(1.2 + step, 0.6) - value(1.2 - step, 0.6)) / (2 * step),
                1e-6);
    EXPECT_NEAR(result.second,
                (value(1.2, 0.6 + step) - value(1.2, 0.6 - step)) / (2 * step),
                1e-6);
}

TEST(D3, InterpolateTakesNearestReferenceWhenWeightsUnderflow) {
    const auto result = d3::interpolate(oxygen_hydrogen(), 100, 100);
    // Nearest reference: O CN 1.9887 with H CN 0.9118 (QE pars.f90).
    EXPECT_DOUBLE_EQ(result.value, 5.3717);
    EXPECT_EQ(result.first, 0);
    EXPECT_EQ(result.second, 0);
}

TEST(D3, PairDifferentiatesBothDampingLaws) {
    for (auto damping : {pw::D3Damping::zero, pw::D3Damping::bj}) {
        auto term = [=](double squared) {
            return d3::pair(damping, squared, 4.5, 15);
        };
        for (double squared : {9.0, 30.0}) // inside and beyond R0²
            EXPECT_NEAR(term(squared).derivative[0],
                        (term(squared + 1e-3).energy
                         - term(squared - 1e-3).energy)
                            / 2e-3,
                        1e-6 * std::abs(term(squared).derivative[0]));
    }
}

TEST(D3, TriangleDifferentiatesAllEdges) {
    std::array<double, 3> sides{30, 35, 40};
    auto term = [&] { return d3::triangle(sides[0], sides[1], sides[2], 90); };
    const auto result = term();
    for (int axis = 0; axis < 3; ++axis) {
        sides[axis] += .001;
        const double upper = term().energy;
        sides[axis] -= .002;
        const double lower = term().energy;
        sides[axis] += .001;
        EXPECT_NEAR(result.derivative[axis], (upper - lower) / .002, 1e-16);
    }
}
