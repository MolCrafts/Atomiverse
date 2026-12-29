/// @file tests/cpu/finite_element/test_euler_bernoulli_beam.cpp
/// @brief Local equilibrium of a straight beam from (0, 0) to (3, 4).
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/finite_element/euler_bernoulli_beam.h"

using ATV::Vec3;
using ATV::cpu::fem::EulerBernoulliBeam;

namespace
{
using Matrix = std::array<double, 36>;
using Field = std::array<double, 6>;
const std::array<Vec3, 2> kGradient{{{-0.12, -0.16, 0}, {0.12, 0.16, 0}}};

void expect_action(const Field& q, const Field& expected)
{
    Matrix matrix{};
    EulerBernoulliBeam(30000, 1000).add(kGradient, 5, matrix);
    for (std::ptrdiff_t row = 0; row < 6; ++row)
    {
        const double force = std::inner_product(q.begin(), q.end(), matrix.begin() + 6 * row, 0.0);
        EXPECT_NEAR(force, expected[row], 1e-12) << "row " << row;
    }
}
} // namespace

TEST(EulerBernoulliBeam, ConstructorRejectsInvalidParameters)
{
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(EulerBernoulliBeam(bad, 1), std::invalid_argument);
        EXPECT_THROW(EulerBernoulliBeam(1, bad), std::invalid_argument);
    }
}

TEST(EulerBernoulliBeam, AddRejectsInvalidGeometryOrMatrix)
{
    const EulerBernoulliBeam beam(1, 1);
    Matrix matrix{};
    EXPECT_THROW(beam.add({}, 5, matrix), std::invalid_argument);
    EXPECT_THROW(beam.add(kGradient, 5, {}), std::invalid_argument);
    for (double h : {0.0, -5.0, 4.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(beam.add(kGradient, h, matrix), std::invalid_argument);
    auto gradient = kGradient;
    gradient[0].x() = 0;
    EXPECT_THROW(beam.add(gradient, 5, matrix), std::invalid_argument);
    gradient = {{{0, 0, -0.2}, {0, 0, 0.2}}};
    EXPECT_THROW(beam.add(gradient, 5, matrix), std::invalid_argument);
    gradient = kGradient;
    gradient[1].y() = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(beam.add(gradient, 5, matrix), std::invalid_argument);
}

TEST(EulerBernoulliBeam, AddAccumulatesSymmetricStiffness)
{
    const EulerBernoulliBeam beam(30000, 1000);
    Matrix matrix{};
    beam.add(kGradient, 5, matrix);
    auto twice = matrix;
    beam.add(kGradient, 5, twice);
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
        {
            EXPECT_EQ(matrix[6 * i + j], matrix[6 * j + i]);
            EXPECT_EQ(twice[6 * i + j], 2 * matrix[6 * i + j]);
        }
    }
}

TEST(EulerBernoulliBeam, AddReversesByPermutingNodes)
{
    const EulerBernoulliBeam beam(30000, 1000);
    Matrix forward{};
    Matrix reverse{};
    beam.add(kGradient, 5, forward);
    beam.add(std::array{kGradient[1], kGradient[0]}, 5, reverse);
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(forward[6 * i + j], reverse[6 * ((i + 3) % 6) + (j + 3) % 6], 1e-12);
    }
}

TEST(EulerBernoulliBeam, AddPreservesRigidModes)
{
    expect_action({1, 0, 0, 1, 0, 0}, {});
    expect_action({0, 1, 0, 0, 1, 0}, {});
    // Rotation by 0.01 rad about the first node gives u = 0.01 (-y, x).
    expect_action({0, 0, 0.01, -0.04, 0.03, 0.01}, {});
}

TEST(EulerBernoulliBeam, AddBalancesTransverseTipForce)
{
    // Euler-Bernoulli cantilever, P = 0.6. w = PL³/(3EI), theta = PL²/(2EI).
    expect_action({0, 0, 0, -0.02, 0.015, 0.0075}, {0.48, -0.36, -3, -0.48, 0.36, 0});
}

TEST(EulerBernoulliBeam, AddBalancesEndCouple)
{
    // M = 1 gives constant curvature M/EI, w = ML²/(2EI), theta = ML/EI.
    expect_action({0, 0, 0, -0.01, 0.0075, 0.005}, {0, 0, -1, 0, 0, 1});
}

TEST(EulerBernoulliBeam, AddBalancesAxialTension)
{
    // N = 6 gives uniform extension NL/EA = 0.001 along (3/5, 4/5).
    expect_action({0, 0, 0, 0.0006, 0.0008, 0}, {-3.6, -4.8, 0, 3.6, 4.8, 0});
}
