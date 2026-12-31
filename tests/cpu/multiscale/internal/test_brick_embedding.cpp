/// @file tests/cpu/multiscale/internal/test_brick_embedding.cpp
/// @brief Analytic trilinear fields and point loads, including signed continuation.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/brick_embedding.h"
#include "extended_precision.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::BrickEmbedding;
using Axes = std::array<std::span<const double>, 3>;
constexpr std::array kUnit{0., 1.};
const Axes kAxes{kUnit, kUnit, kUnit};
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kInf = std::numeric_limits<double>::infinity();

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_EQ(actual[d], expected[d]);
}

TEST(BrickEmbedding, ConstructorRequiresFiniteIncreasingAxesAndNonemptyFiniteSites)
{
    std::array<Vec3, 1> sites{};
    EXPECT_THROW((void)BrickEmbedding(kAxes, {}), std::invalid_argument);
    for (const auto& axis : std::vector<std::vector<double>>{
             {}, {0}, {0, 0}, {0, 1, 0}, {-kInf, 0}, {0, kInf}, {0, std::numeric_limits<double>::quiet_NaN()}})
        EXPECT_THROW((void)BrickEmbedding({kUnit, axis, kUnit}, sites), std::invalid_argument);
    for (double bad : {kInf, -kInf, std::numeric_limits<double>::quiet_NaN()})
    {
        sites[0].z() = bad;
        EXPECT_THROW((void)BrickEmbedding(kAxes, sites), std::invalid_argument);
    }
}

TEST(BrickEmbedding, ConstructorUsesFivePercentOfEachOuterCellInPhysicalCoordinates)
{
    constexpr std::array x{2., 3., 6.};
    constexpr std::array y{-2., 0., 1.};
    constexpr std::array z{-10., -3., 1.5};
    const Axes axes{x, y, z};
    const Vec3 lower{1.95, -2.1, -10.35};
    const Vec3 upper{6.15, 1.05, 1.725};
    for (int d = 0; d < 3; ++d)
    {
        for (double direction : {-kInf, kInf})
        {
            const double face = direction < 0 ? lower[d] : upper[d];
            std::array point{Vec3{3, 0, 0}};
            for (double q : {face, std::nextafter(face, -direction)})
            {
                point[0][d] = q;
                EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
            }
            point[0][d] = std::nextafter(face, direction);
            EXPECT_THROW((void)BrickEmbedding(axes, point), std::invalid_argument);
        }
    }
}

TEST(BrickEmbedding, ConstructorLimitsTheAbsoluteRowSumEvenInsideTheGeometricAllowance)
{
    // At (-1,-1,0) the row 1-norm is (24/22)(22/20) = 6/5.
    constexpr std::array x{0., 22.};
    constexpr std::array y{0., 20.};
    const Axes axes{x, y, kUnit};
    std::array point{Vec3{-1, -1, 0}};
    EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
    point[0].x() = std::nextafter(-1., -kInf);
    EXPECT_THROW((void)BrickEmbedding(axes, point), std::invalid_argument);
    point[0].x() = std::nextafter(-1., kInf);
    EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
}

TEST(BrickEmbedding, ConstructorAcceptsTheClosedRowLimitAfterIndependentAxisScaling)
{
    // (24/22)(22/20) = 6/5 exactly, even when separate products round differently.
    const double s = std::ldexp(1000000011., -30);
    const double t = std::ldexp(1000000001., -30);
    const std::array x{0., 22 * s};
    const std::array y{0., 20 * t};
    const Axes axes{x, y, kUnit};
    std::array point{Vec3{-s, -t, 0}};
    EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
    point[0].x() = std::nextafter(-s, -kInf);
    EXPECT_THROW((void)BrickEmbedding(axes, point), std::invalid_argument);
    point[0].x() = std::nextafter(-s, kInf);
    EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
}

TEST(BrickEmbedding, ConstructorRejectsAnyThirdAxisExtensionAtTheTwoAxisLimit)
{
    // The first two factors already multiply to 6/5. Even the least positive excess is inadmissible.
    constexpr std::array x{0., 22.};
    constexpr std::array y{0., 20.};
    for (double shift : {0x1p-70, std::numeric_limits<double>::denorm_min()})
    {
        const std::array point{Vec3{-1, -1, -shift}};
        EXPECT_THROW((void)BrickEmbedding({x, y, kUnit}, point), std::invalid_argument);
    }
}

TEST(BrickEmbedding, ConstructorResolvesTheScaledThreeAxisLimitAndItsNeighbors)
{
    // The exact product (32/30)(34/32)(36/34) telescopes to 6/5.
    for (int exponent : {-950, 0, 950})
    {
        const double s = std::ldexp(1000000011., exponent - 30);
        const double t = std::ldexp(1000000001., exponent - 30);
        const double u = std::ldexp(1000000033., exponent - 30);
        const std::array x{0., 30 * s};
        const std::array y{-32 * t, 0.};
        const std::array z{0., 34 * u};
        const Axes axes{x, y, z};
        const Vec3 limit{-s, t, -u};
        std::array point{limit};
        EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
        for (int d = 0; d < 3; ++d)
        {
            point[0] = limit;
            point[0][d] = std::nextafter(limit[d], 0.);
            EXPECT_NO_THROW((void)BrickEmbedding(axes, point));
            point[0][d] = std::nextafter(limit[d], std::copysign(kInf, limit[d]));
            EXPECT_THROW((void)BrickEmbedding(axes, point), std::invalid_argument);
        }
    }
}

TEST(BrickEmbedding, ReferenceKeepsAnOwnedCopyInSiteOrder)
{
    std::array sites{Vec3{1, 0, 1}, Vec3{0.25, 0.75, -0.03125}};
    const BrickEmbedding map(kAxes, sites);
    sites = {};
    ASSERT_EQ(map.reference().size(), 2u);
    expect_vector(map.reference()[0], {1, 0, 1});
    expect_vector(map.reference()[1], {0.25, 0.75, -0.03125});
}

TEST(BrickEmbedding, InterpolateReproducesMultilinearPolynomialsAcrossNonuniformCells)
{
    constexpr std::array x{-3., -1., 3.};
    constexpr std::array z{2., 4., 12.};
    constexpr std::array y{1., 9.};
    const auto field = [](const Vec3& q) {
        return Vec3{2 + 3 * q.x() - q.y() + 4 * q.z(), q.x() * q.y() * q.z(), q.x() * q.z() - 3 * q.y()};
    };
    std::vector<Vec3> nodes;
    for (double c : z)
    {
        for (double b : y)
        {
            for (double a : x)
                nodes.push_back(field({a, b, c}));
        }
    }
    std::array sites{Vec3{3.125, 3, 10}, Vec3{-1, 1, 4}, Vec3{-3.0625, 8, 2}, Vec3{0, 7, 4.5}};
    BrickEmbedding map({x, y, z}, sites);
    ASSERT_EQ(map.nodes(), nodes.size());
    map.interpolate(nodes, sites);
    for (std::size_t i = 0; i < sites.size(); ++i)
        expect_vector(sites[i], field(map.reference()[i]));
}

TEST(BrickEmbedding, ScatterRetainsSignedFaceReactionsAndAddsCoincidentContributions)
{
    // Products of (33,-1)/32, (3,1)/4 and (1,1)/2, followed by a point load at node 1.
    const std::array sites{Vec3{-1. / 32, 0.25, 0.5}, Vec3{1, 0, 0}};
    BrickEmbedding map(kAxes, sites);
    const std::array loads{Vec3{256, -512, 128}, Vec3{2, -1, 4}};
    std::array<Vec3, 8> nodes{};
    map.scatter(loads, nodes);
    constexpr std::array numerator{99., -3., 33., -1., 99., -3., 33., -1.};
    for (int i = 0; i < 8; ++i)
        expect_vector(nodes[i], loads[0] * (numerator[i] / 256) + (i == 1 ? loads[1] : Vec3::zeros()));
}

TEST(BrickEmbedding, InterpolateReadsTheEntireInputBeforeOverlappingWriteback)
{
    const std::array sites{Vec3{0, 0, 0}, Vec3{1, 0, 0}};
    BrickEmbedding map(kAxes, sites);
    std::array<Vec3, 8> v{{{1, 2, 3}, {4, 5, 6}}};
    map.interpolate(v, std::span(v).subspan(1, 2));
    expect_vector(v[1], {1, 2, 3});
    expect_vector(v[2], {4, 5, 6});
}

TEST(BrickEmbedding, ScatterReadsTheEntireInputBeforeOverlappingWriteback)
{
    const std::array sites{Vec3{0, 0, 0}, Vec3{1, 0, 0}};
    BrickEmbedding map(kAxes, sites);
    std::array<Vec3, 9> v{{{1, 2, 3}, {4, 5, 6}}};
    map.scatter(std::span(v).first(2), std::span(v).last(8));
    expect_vector(v[1], {1, 2, 3});
    expect_vector(v[2], {4, 5, 6});
    for (std::size_t i = 3; i < v.size(); ++i)
        expect_vector(v[i], Vec3::zeros());
}

TEST(BrickEmbedding, InterpolateRetainsSmallTermsBetweenOpposingLargeFields)
{
    std::array point{Vec3{0.5, 0.5, 0}};
    BrickEmbedding map(kAxes, point);
    const std::array<Vec3, 8> v{{{kMax, kMax, 0}, {1, kMax, 0}, {-kMax, kMax, 0}, {2, kMax, 0}}};
    map.interpolate(v, point);
    expect_vector(point[0], {0.75, kMax, 0});
}

TEST(BrickEmbedding, InterpolatePreservesExtremeTranslationsAtAnExtendedSite)
{
    std::array<Vec3, 8> v;
    v.fill({kMax, -kMax, 1});
    std::array sites{Vec3{-0.03, 0.43, 0.27}, Vec3{0.29, 0.82, 1.03}, Vec3{1.05, 0.1, 0.31}};
    BrickEmbedding map(kAxes, sites);
    map.interpolate(v, sites);
    for (const auto& site : sites)
        expect_vector(site, v[0]);
}

TEST(BrickEmbedding, InterpolateIgnoresInactiveCornersForAConstantFaceField)
{
    std::array<Vec3, 8> v{};
    for (int i = 4; i < 8; ++i)
        v[i] = {kMax, -kMax, 1};
    std::array point{Vec3{0.01, 0.22, 1}};
    BrickEmbedding map(kAxes, point);
    map.interpolate(v, point);
    expect_vector(point[0], v[4]);
}

TEST(BrickEmbedding, InterpolateResolvesSmallSignedWeightsNearTheUpperFace)
{
    // Even when 1 + q rounds to 1, the left shape function at q on [-1,0] is -q.
    constexpr std::array x{-1., 0.};
    std::array sites{Vec3{0x1p-1000, 0, 0}, Vec3{-0x1p-1000, 0, 0}};
    BrickEmbedding map({x, kUnit, kUnit}, sites);
    std::array<Vec3, 8> v{};
    v[0].x() = 0x1p1000;
    map.interpolate(v, sites);
    expect_vector(sites[0], {-1, 0, 0});
    expect_vector(sites[1], {1, 0, 0});
}

TEST(BrickEmbedding, ScatterCancelsLargeForcesWithoutOverflowingIntermediateSums)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    const std::array<Vec3, 4> sites{};
    BrickEmbedding map(kAxes, sites);
    const std::array loads{Vec3{kMax, kMax, 0}, Vec3{kMax, 1, 0}, Vec3{-kMax, -kMax, 0}, Vec3{-kMax, 2, 0}};
    std::array<Vec3, 8> nodes{};
    map.scatter(loads, nodes);
    expect_vector(nodes[0], {0, 3, 0});
}

TEST(BrickEmbedding, InterpolatePreservesOutputsOnRejectionAndReusesTheWorkspace)
{
    std::array sites{Vec3{1, 1, 1}, Vec3{-0.03125, 0, 0}};
    BrickEmbedding map(kAxes, sites);
    std::array<Vec3, 8> nodes{};
    EXPECT_THROW(map.interpolate({}, sites), std::invalid_argument);
    EXPECT_THROW(map.interpolate(nodes, {}), std::invalid_argument);
    nodes[2].x() = std::numeric_limits<double>::quiet_NaN(); // Zero weight at both sites.
    EXPECT_THROW(map.interpolate(nodes, sites), std::invalid_argument);
    nodes[2].x() = 0;
    nodes[0].z() = kMax; // 33/32 times this field overflows at the last site only.
    EXPECT_THROW(map.interpolate(nodes, sites), std::invalid_argument);
    for (int i = 0; i < 2; ++i)
        expect_vector(sites[i], map.reference()[i]);
    nodes[0].z() = 0;
    map.interpolate(nodes, sites);
    for (const auto& value : sites)
        expect_vector(value, Vec3::zeros());
}

TEST(BrickEmbedding, ScatterPreservesOutputsOnRejectionAndOverwritesEveryNodeOnRetry)
{
    const std::array sites{Vec3{1, 1, 1}, Vec3{1, 1, 1}};
    BrickEmbedding map(kAxes, sites);
    std::array<Vec3, 8> nodes;
    nodes.fill({1, 2, 3});
    std::array loads{Vec3{0, 0, kMax}, Vec3{0, 0, kInf}};
    EXPECT_THROW(map.scatter({}, nodes), std::invalid_argument);
    EXPECT_THROW(map.scatter(loads, {}), std::invalid_argument);
    EXPECT_THROW(map.scatter(loads, nodes), std::invalid_argument);
    loads[1].z() = kMax;
    EXPECT_THROW(map.scatter(loads, nodes), std::invalid_argument);
    for (const auto& value : nodes)
        expect_vector(value, {1, 2, 3});
    loads = {};
    map.scatter(loads, nodes);
    for (const auto& value : nodes)
        expect_vector(value, Vec3::zeros());
}

TEST(BrickEmbedding, FreeWeightsPreservesSignedColumnsAndRejectsChangesToUnusedNodes)
{
    // A point on the lower face is clamped. The other is 1/32 beyond
    // the upper left edge along x. No site uses the far lower corner.
    const std::array sites{Vec3::zeros(), Vec3{-1. / 32, 0, 1}};
    BrickEmbedding embedding(kAxes, sites);
    std::array grid{Vec3::zeros(),  Vec3::unit_x(), Vec3::unit_y(), Vec3{1, 1, 0},
                    Vec3::unit_z(), Vec3{1, 0, 1},  Vec3{0, 1, 1},  Vec3{1, 1, 1}};
    const std::vector<double> expected{0, 0, 0, 0, 33. / 32, -1. / 32, 0, 0};
    EXPECT_EQ(embedding.free_weights(grid, 4), expected);
    EXPECT_THROW((void)embedding.free_weights(grid, 0), std::invalid_argument);
    EXPECT_THROW((void)embedding.free_weights(grid, 9), std::invalid_argument);
    EXPECT_THROW((void)embedding.free_weights(std::span(grid).last(7), 4), std::invalid_argument);
    grid[3].x() = std::nextafter(1., 0.);
    EXPECT_THROW((void)embedding.free_weights(grid, 4), std::invalid_argument);
}
} // namespace
