/// @file tests/cpu/multiscale/internal/test_thermal_mode.cpp
/// @brief Analytic equal-mass residuals and limits of the contact plane.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_mode.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::thermal_mode;

TEST(ThermalMode, ThermalModeSeparatesTheNormalBilinearFieldOnASymmetricPlane)
{
    // On this 24-site stencil xy is orthogonal to 1, x and y. The added
    // translation, spin and symmetric strain span all nine excluded motions.
    std::vector<Vec3> positions;
    std::vector<Vec3> velocities;
    std::vector<Vec3> expected;
    for (int i = -3; i <= 3; ++i)
    {
        for (int j = -3; j <= 3; ++j)
        {
            if ((i + j) % 2 != 0)
            {
                const double x = 1.75 * i;
                const double y = 1.75 * j;
                const Vec3 p{x, y, 0};
                positions.push_back(Vec3{0x1p30, -0x1p28, 1} + p);
                expected.emplace_back(0, 0, 0.0004 * x * y);
                const auto drift = Vec3{0.001, -0.003, 0.002} + Vec3{0.0003, -0.0007, 0.0002}.cross(p);
                const Vec3 strain{2 * x - y, 3 * y - x, 0};
                velocities.push_back(drift + strain * 1e-4 + expected.back());
            }
        }
    }
    const auto r = thermal_mode(positions, velocities);
    ASSERT_EQ(r.size(), 24U);
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(r[i][k], expected[i][k], 1e-15);
    }
}

TEST(ThermalMode, ThermalModeSeparatesTiltsFromResidualsOnARotatedWarpedPatch)
{
    // X=2s, Y=t and Z=st/4 are orthogonal for independent signs s,t.
    // R=(8st,4st,s+t+st/2) satisfies R_x.Z=R_z.X and R_y.Z=R_z.Y.
    // Its two tangent components are also orthogonal to both X and Y.
    const auto rotate = [](Vec3 v) {
        return (Vec3{2, -1, 2} * v.x() + Vec3{2, 2, -1} * v.y() + Vec3{-1, 2, 2} * v.z()) / 3;
    };
    std::vector<Vec3> positions;
    std::vector<Vec3> velocities;
    std::vector<Vec3> expected;
    for (double s : {-1., 1.})
    {
        for (double t : {-1., 1.})
        {
            const Vec3 p{2 * s, t, s * t / 4};
            const Vec3 r{8 * s * t, 4 * s * t, s + t + s * t / 2};
            const auto drift = Vec3{2, -3, 1} + Vec3{-2, 1, 3}.cross(p) + Vec3{4 * s - t, 3 * t - 2 * s, 0};
            positions.push_back(rotate(p));
            velocities.push_back(rotate(drift + r));
            expected.push_back(rotate(r));
        }
    }
    const auto r = thermal_mode(positions, velocities);
    ASSERT_EQ(r.size(), expected.size());
    for (std::size_t i = 0; i < r.size(); ++i)
    {
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(r[i][k], expected[i][k], 1e-12);
    }
}

using Patch = std::array<Vec3, 4>;

Patch patch(double y, double z = 0) { return {{{-1, -y, z}, {-1, y, -z}, {1, -y, -z}, {1, y, z}}}; }

Patch fluctuation(double a) { return {{{1, 0, a}, {1, 0, -a}, {1, 0, -a}, {1, 0, a}}}; }

TEST(ThermalMode, ThermalModeRequiresTwoResolvedTangentsAndSixIndependentFields)
{
    // Orthogonal columns of lengths 2 and 2y. The field singular-value
    // ratio y/sqrt(2) can fail even when the positional ratio y passes.
    const auto v = fluctuation(1);
    for (double y : {0., 1e-12, 1.25e-10})
        EXPECT_THROW((void)thermal_mode(patch(y), v), std::invalid_argument);
    const auto r = thermal_mode(patch(1.5e-10), v);
    ASSERT_EQ(r.size(), v.size());
    for (std::size_t i = 0; i < r.size(); ++i)
        EXPECT_NEAR(r[i].z(), v[i].z(), 1e-12);
}

TEST(ThermalMode, ThermalModeResolvesAnObliqueSlenderPlane)
{
    // The two spanning vectors are orthogonal and have length three.
    // On the plane every vector-valued affine field is excluded. The x^2
    // fluctuation about its mean and the xy product are orthogonal to it.
    std::vector<Vec3> p;
    std::vector<Vec3> v;
    std::vector<Vec3> expected;
    for (double x : {-2., -1., 1., 2.})
    {
        for (double y : {-1., 1.})
        {
            p.push_back(Vec3{1, 2, 2} * x + Vec3{2, 1, -2} * (0x1p-31 * y));
            v.emplace_back(0.003 * y, 0.004 * x * x, 0.003 * x * y);
            expected.emplace_back(0, 0.004 * (x * x - 2.5), 0.003 * x * y);
        }
    }
    const auto r = thermal_mode(p, v);
    ASSERT_EQ(r.size(), expected.size());
    for (std::size_t i = 0; i < r.size(); ++i)
        EXPECT_NEAR((r[i] - expected[i]).norm(), 0, 1e-15);
}

TEST(ThermalMode, ThermalModeRejectsAnIndeterminateNormal)
{
    for (double z : {0.5, 0.5 - 1e-12})
        EXPECT_THROW((void)thermal_mode(patch(0.5, z), fluctuation(1)), std::invalid_argument);
}

TEST(ThermalMode, ThermalModeRejectsNearlyEqualThicknessAndWidth)
{
    // A near tie of the two smaller singular values magnifies a perturbation
    // of order 1e-15 in the yz block. Such a cloud has no stable contact plane.
    std::vector<Vec3> p;
    std::vector<Vec3> v;
    for (double x : {-2., 2.})
    {
        for (double y : {-1., 1.})
        {
            for (double z : {-1., 1.})
            {
                p.emplace_back(x, y, (1 - 3e-10) * z + 1e-15 * y);
                v.emplace_back(0.003 * (y + z), 0, 0);
            }
        }
    }
    EXPECT_THROW((void)thermal_mode(p, v), std::invalid_argument);
    EXPECT_THROW((void)thermal_mode(patch(0.5, 0.4999), fluctuation(1)), std::invalid_argument);
    EXPECT_EQ(thermal_mode(patch(0.5, 0.499), fluctuation(1)).size(), 4U);
}

TEST(ThermalMode, ThermalModeRejectsPureTranslationRotationAndStrain)
{
    const auto p = patch(0.75);
    Patch spin;
    Patch strain;
    Patch zero;
    zero.fill(Vec3::zeros());
    for (std::size_t i = 0; i < p.size(); ++i)
    {
        spin[i] = Vec3{0.24, 0.85, -0.42}.cross(p[i]) + Vec3{0.03, 0.01, 0.17};
        strain[i] = {2 * p[i].x() - p[i].y(), 3 * p[i].y() - p[i].x(), 0};
    }
    for (const auto& v : {zero, fluctuation(0), spin, strain})
        EXPECT_THROW((void)thermal_mode(p, v), std::invalid_argument);
}

TEST(ThermalMode, ThermalModeResolvesOnlyFluctuationsAboveTheConditionedNoiseFloor)
{
    for (double y : {1., 0x1p-16})
    {
        const double floor = 64 * std::numeric_limits<double>::epsilon() * std::numbers::sqrt2 / y;
        EXPECT_THROW((void)thermal_mode(patch(y), fluctuation(0.9 * floor)), std::invalid_argument);
        const auto v = fluctuation(1.1 * floor);
        const auto r = thermal_mode(patch(y), v);
        ASSERT_EQ(r.size(), v.size());
        for (std::size_t i = 0; i < r.size(); ++i)
            EXPECT_NEAR(r[i].z(), v[i].z(), floor * 1e-12);
    }
}

TEST(ThermalMode, ThermalModeIsIndependentOfLengthAndVelocityScales)
{
    // Squaring these lengths or speeds directly would underflow or overflow.
    for (double scale : {1e-200, 1e200})
    {
        auto p = patch(0.5);
        auto v = fluctuation(1);
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            p[i] = p[i] * scale;
            v[i] = v[i] / scale;
        }
        const auto r = thermal_mode(p, v);
        ASSERT_EQ(r.size(), v.size());
        for (std::size_t i = 0; i < r.size(); ++i)
            EXPECT_NEAR(r[i].z() / v[i].z(), 1, 1e-12);
    }
}

TEST(ThermalMode, ThermalModeRejectsResidualOverflow)
{
    // Normal speeds -M at the four corners and +M at the center leave
    // the central atom at 8M/5 after removing the mean.
    const auto corners = patch(1);
    std::vector<Vec3> p(corners.begin(), corners.end());
    p.push_back(Vec3::zeros());
    const double limit = std::numeric_limits<double>::max();
    std::vector<Vec3> v(5, Vec3{0, 0, -limit});
    v.back().z() = limit;
    EXPECT_THROW((void)thermal_mode(p, v), std::invalid_argument);
}

TEST(ThermalMode, ThermalModeRejectsInsufficientMismatchedOrNonfiniteData)
{
    const auto p = patch(1);
    const auto v = fluctuation(1);
    EXPECT_THROW((void)thermal_mode({}, {}), std::invalid_argument);
    EXPECT_THROW((void)thermal_mode(std::span(p).first(3), std::span(v).first(3)), std::invalid_argument);
    EXPECT_THROW((void)thermal_mode(p, std::span(v).first(3)), std::invalid_argument);
    Patch coincident;
    coincident.fill(Vec3::zeros());
    EXPECT_THROW((void)thermal_mode(coincident, v), std::invalid_argument);
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        auto q = p;
        auto u = v;
        q.back().z() = bad;
        u.back().x() = bad;
        EXPECT_THROW((void)thermal_mode(q, v), std::invalid_argument);
        EXPECT_THROW((void)thermal_mode(p, u), std::invalid_argument);
    }
}

} // namespace
