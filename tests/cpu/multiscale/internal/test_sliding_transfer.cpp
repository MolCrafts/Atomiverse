/// @file tests/cpu/multiscale/internal/test_sliding_transfer.cpp
/// @brief Closed-form Q1 path integrals on rectangular grids.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/sliding_transfer.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::sliding_transfer;
using ATV::cpu::multiscale::internal::sliding_weights;
using ATV::cpu::multiscale::internal::SlidingFrame;
using ATV::cpu::multiscale::internal::SlidingWeights;
using Positions = std::span<const Vec3>;

struct PointFrame
{
    Vec3 point;
    Vec3 force = Vec3::zeros();
    double rate = 0;
    std::vector<double> heights, temperatures;

    PointFrame(std::size_t nodes, Vec3 position) : point(std::move(position)), heights(nodes), temperatures(nodes) {}

    [[nodiscard]] SlidingFrame view() const { return {{&point, 1}, {&force, 1}, {&rate, 1}, heights, temperatures}; }
};

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(actual[d], expected[d], 1e-12);
}

constexpr std::array unit{0.0, 1.0};

void expect_weights(const SlidingWeights& result, std::span<const int> numerators, double denominator,
                    std::size_t events)
{
    EXPECT_EQ(result.events, events);
    ASSERT_EQ(result.weights.size(), numerators.size());
    double sum = 0;
    for (std::size_t n = 0; n < numerators.size(); ++n)
    {
        EXPECT_GE(result.weights[n], 0);
        EXPECT_NEAR(result.weights[n], numerators[n] / denominator, 1e-13);
        sum += result.weights[n];
    }
    EXPECT_NEAR(sum, 1, 1e-13);
}

TEST(SlidingTransfer, SlidingWeightsAveragesEqualStepsAndAtomsByDuration)
{
    const std::array x{0.0, 1.0, 2.0};
    const std::array<Vec3, 2> a{{{0, 0, -1e308}, {2, 1, 0}}};
    const std::array<Vec3, 2> b{{{2, 0, 1e308}, {2, 1, 1}}};
    // The first track contributes (1,2,1)/4 on the bottom edge. The other three stay at nodes.
    const auto result = sliding_weights(x, unit, std::array<Positions, 3>{a, b, b});
    expect_weights(result, std::array{1, 2, 5, 0, 0, 8}, 16, 1);
}

TEST(SlidingTransfer, SlidingWeightsCountsCornersOnceAndSkipsFrameEndpoints)
{
    const std::array axis{0.0, 1.0, 2.0};
    const std::array<Vec3, 2> a{{{0, 0, 0}, {2, 2, 0}}};
    const std::array<Vec3, 2> mid{{{1, 1, 0}, {1, 1, 0}}};
    const std::array<Vec3, 2> b{{a[1], a[0]}};
    // Each diagonal half has local integrals (2,1,2,1)/6, in cyclic order.
    const std::array shares{2, 1, 0, 1, 4, 1, 0, 1, 2};
    expect_weights(sliding_weights(axis, axis, std::array<Positions, 2>{a, b}), shares, 12, 2);
    expect_weights(sliding_weights(axis, axis, std::array<Positions, 3>{a, mid, b}), shares, 12, 0);
}

TEST(SlidingTransfer, SlidingWeightsIntegratesUnequalCellsInBothDirections)
{
    const std::array x{0.0, 1.0, 3.0};
    const std::array y{0.0, 1.0, 2.0};
    const std::array a{Vec3{0, 0, 0}};
    const std::array b{Vec3{3, 2, 0}};
    // Integrate products of linear factors at x=3s, y=2s with cuts at 1/3 and 1/2.
    const std::array shares{56, 51, 1, 16, 138, 62, 0, 27, 81};
    expect_weights(sliding_weights(x, y, std::array<Positions, 2>{a, b}), shares, 432, 2);
    expect_weights(sliding_weights(x, y, std::array<Positions, 2>{b, a}), shares, 432, 2);
}

TEST(SlidingTransfer, SlidingWeightsTracksTheSameLayerAcrossFourDrifts)
{
    // In half-lattice units the 24 points have odd i+j. Integrate the x hats by trapezoids,
    // splitting the first drift of i=4 in half. Each y hat is constant along its track.
    const std::array axis{0.0, 4.0, 8.0};
    const std::array offsets{-0.125, 0.125, 0.25, 0.375, 0.5};
    std::array<std::vector<Vec3>, 5> points;
    std::array<Positions, 5> frames;
    for (std::size_t step = 0; step < frames.size(); ++step)
    {
        for (int i = 1; i < 8; ++i)
        {
            for (int j = 1; j < 8; ++j)
            {
                if ((i + j) % 2 == 1)
                    points[step].emplace_back(i + offsets[step], j, 0);
            }
        }
        frames[step] = points[step];
    }
    const auto fixed = sliding_weights(axis, axis, std::array{frames.front(), frames.front()});
    expect_weights(fixed, std::array{560, 1520, 480, 1664, 4064, 1440, 560, 1520, 480}, 12288, 0);
    const auto moving = sliding_weights(axis, axis, frames);
    expect_weights(moving, std::array{453, 1504, 603, 1358, 4032, 1778, 453, 1504, 603}, 12288, 4);
}

TEST(SlidingTransfer, SlidingWeightsAccumulatesRepeatedStationaryPoints)
{
    const std::vector<Vec3> points(250000, {0.1, 0.2, 0});
    // The constant shape values are (0.9,0.1) times (0.8,0.2).
    const auto result = sliding_weights(unit, unit, std::array<Positions, 2>{points, points});
    expect_weights(result, std::array{72, 8, 18, 2}, 100, 0);
}

TEST(SlidingTransfer, SlidingWeightsRejectsInvalidFramesAndAxes)
{
    const std::array a{Vec3{0, 0, 0}};
    std::array b{Vec3{1, 1, 1}};
    const std::array<Positions, 2> path{a, b};
    const std::array<Positions, 2> empty{};
    EXPECT_THROW((void)sliding_weights(unit, unit, {}), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights(unit, unit, std::span(path).first<1>()), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights(unit, unit, empty), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights(unit, unit, std::array<Positions, 3>{a, b, {}}), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights({}, unit, path), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights(unit, std::array{1.0, 1.0}, path), std::invalid_argument);
    EXPECT_THROW((void)sliding_weights(std::array{-1e308, 1e308}, unit, path), std::invalid_argument);
    for (int d = 0; d < 3; ++d)
    {
        b[0][d] = std::numeric_limits<double>::infinity();
        EXPECT_THROW((void)sliding_weights(unit, unit, path), std::invalid_argument);
        b[0][d] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW((void)sliding_weights(unit, unit, path), std::invalid_argument);
        b[0][d] = 1;
    }
    b[0].y() = std::nextafter(1.0, 2.0);
    EXPECT_THROW((void)sliding_weights(unit, unit, path), std::invalid_argument);
}

TEST(SlidingTransfer, SlidingWeightsRejectsUnresolvedCrossings)
{
    const std::array x{-8.0, 1.0, 8.0};
    const std::array y{-8.0, std::nextafter(1.0, 2.0), 8.0};
    const std::array a{Vec3{-8, -8, 0}};
    const std::array b{Vec3{8, 8, 0}};
    EXPECT_THROW((void)sliding_weights(x, y, std::array<Positions, 2>{a, b}), std::invalid_argument);
    const std::array c{Vec3{-8, 0, 0}};
    const std::array d{Vec3{1e-20, 1, 0}};
    EXPECT_THROW((void)sliding_weights(std::array{-8.0, 0.0, 1.0}, unit, std::array<Positions, 2>{c, d}),
                 std::invalid_argument);
}

TEST(SlidingTransfer, SlidingTransferIntegratesThreeCrossingsAndCorrectsWholeStepKicks)
{
    const std::array x{0.0, 1.0, 2.0, 3.0};
    const std::array y{0.0, 1.0, 2.0};
    PointFrame a(12, {0.25, 0.25, 3});
    PointFrame b(12, {2.75, 1.75, 4});
    a.force = {1, 2, 1};
    b.force = {2, 1, 3};
    for (std::size_t j = 0; j < y.size(); ++j)
    {
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const auto n = i + x.size() * j;
            a.heights[n] = x[i] * x[i] + y[j] * y[j];
            b.heights[n] = 2 * a.heights[n] + x[i] * y[j];
        }
    }

    // Integrate 3 H_i(s) (1+s, 2-s, 1+2s) on the four spans cut at 3/10, 1/2 and 7/10.
    const std::array<Vec3, 12> impulse{{{7047, 12393, 7614},
                                        {13281, 19839, 15522},
                                        {672, 768, 864},
                                        {0, 0, 0},
                                        {4833, 8127, 5346},
                                        {34711, 42329, 43742},
                                        {42329, 34711, 58978},
                                        {8127, 4833, 11934},
                                        {0, 0, 0},
                                        {768, 672, 1056},
                                        {19839, 13281, 28638},
                                        {12393, 7047, 18306}}};
    for (double sign : {1.0, -1.0})
    {
        const double scale = sign > 0 ? 1 : 2.5;
        const auto result =
            sliding_transfer(x, y, sign > 0 ? a.view() : b.view(), sign > 0 ? b.view() : a.view(), 3 * scale);
        EXPECT_EQ(result.events, 3U);
        EXPECT_EQ(result.loaded_events, 3U);
        ASSERT_EQ(result.impulse.size(), impulse.size());
        for (std::size_t i = 0; i < impulse.size(); ++i)
            expect_vector(result.impulse[i], impulse[i] * (scale / 32000));
        expect_vector(result.surface_moment, Vec3{-207643, 280207, 10000} * (scale / 8000));
        expect_vector(result.gap_moment, Vec3{137643, -234207, 0} * (scale / 8000));
        expect_vector(result.kick_correction, Vec3{2, -2, -2} * scale);
        EXPECT_NEAR(result.nodal_work, sign * 889 / 60, 1e-12);
        EXPECT_NEAR(result.slip_work, sign * 1291 / 24, 1e-12);
        EXPECT_NEAR(result.gap_work, sign * -7273 / 120, 1e-12);
        EXPECT_NEAR(result.work, sign * 8, 1e-12);
    }
}

TEST(SlidingTransfer, SlidingTransferPairsSignedHeatWithTimeDependentTemperature)
{
    const std::array x{0.0, 1.0, 3.0};
    const std::array y{0.0, 1.0, 2.0};
    PointFrame a(9, {0, 0, 0});
    PointFrame b(9, {3, 2, 0});
    a.rate = -1;
    b.rate = 1;
    for (std::size_t n = 0; n < 9; ++n)
    {
        a.temperatures[n] = x[n % 3] * y[n / 3];
        b.temperatures[n] = 2 * a.temperatures[n];
    }

    // Integrals of H and (2s-1) H for x=3s, y=2s on [0,1/3], [1/3,1/2], [1/2,1].
    const std::array weights{56, 51, 1, 16, 138, 62, 0, 27, 81};
    const std::array heat{-272, -159, -1, -64, -66, 130, 0, 81, 351};
    for (double dt : {1.0, 3.0})
    {
        const auto result = sliding_transfer(x, y, a.view(), b.view(), dt);
        ASSERT_EQ(result.weights.size(), weights.size());
        ASSERT_EQ(result.heat.size(), heat.size());
        EXPECT_EQ(result.events, 2U);
        EXPECT_EQ(result.loaded_events, 0U);
        for (std::size_t i = 0; i < heat.size(); ++i)
        {
            EXPECT_NEAR(result.weights[i], weights[i] / 432.0, 1e-13);
            EXPECT_NEAR(result.heat[i], dt * heat[i] / 2592, 1e-13);
        }
        // Zero net heat, but integral (2s-1) × 6s²(1+s) ds = 19/10.
        EXPECT_NEAR(result.thermal_dual, dt * 19 / 10, 1e-12);
    }
}

TEST(SlidingTransfer, SlidingTransferPreservesEachTrackDurationAndBoundaryOwnership)
{
    const std::array x{0.0, 1.0, 2.0};
    const std::array<Vec3, 3> p{{{0.25, 0.5, 0}, {1, 1, 0}, {2, 0, 0}}};
    const std::array<Vec3, 3> q{{{1.75, 0.5, 0}, {1, 1, 0}, {1, 0, 0}}};
    const std::array<Vec3, 3> f{Vec3::unit_z(), Vec3::unit_y(), Vec3::unit_x()};
    const std::array rates{1.0, -2.0, 3.0};
    const std::array<double, 6> zero{};
    const auto result = sliding_transfer(x, unit, {p, f, rates, zero, zero}, {q, f, rates, zero, zero}, 1);
    EXPECT_EQ(result.events, 1U);
    EXPECT_EQ(result.loaded_events, 1U);
    // The split track has columns (3,10,3)/16. A single Simpson panel gives (1,6,1)/8.
    const std::array share{3, 10, 3, 3, 10, 3};
    for (std::size_t i = 0; i < share.size(); ++i)
    {
        const double first = share[i] / 32.0;
        const double second = i == 4 ? 1 : 0;
        const double third = i == 1 || i == 2 ? 0.5 : 0;
        EXPECT_NEAR(result.weights[i], (first + second + third) / 3, 1e-13);
        EXPECT_NEAR(result.heat[i], first - 2 * second + 3 * third, 1e-13);
        expect_vector(result.impulse[i], {third, second, first});
    }
}

TEST(SlidingTransfer, SlidingTransferPreservesWorkFarFromTheOrigin)
{
    // With u=s and nodal height z+s at u=1 the surface rises by s².
    // Both partial derivatives are s. Each work is integral s(1+s) ds.
    for (double x : {0., 0x1p30})
    {
        for (double z : {0., 0x1p50})
        {
            PointFrame a(4, {x, 0, z});
            PointFrame b(4, {x + 1, 0, z});
            a.force = {0, 0, 1};
            b.force = {0, 0, 2};
            a.heights.assign(4, z);
            b.heights = {z, z + 1, z, z + 1};
            const auto result = sliding_transfer(std::array{x, x + 1}, unit, a.view(), b.view(), 1);
            EXPECT_NEAR(result.nodal_work, 5. / 6, 1e-13);
            EXPECT_NEAR(result.slip_work, 5. / 6, 1e-13);
            EXPECT_NEAR(result.gap_work, -5. / 3, 1e-13);
            EXPECT_DOUBLE_EQ(result.surface_moment.y(), -(1.5 * x + 5. / 6));
            EXPECT_NEAR(result.kick_correction.y(), -1. / 6, 1e-13);

            // With a constant horizontal force, the gap moment is −integral s² ds.
            a.force = b.force = Vec3::unit_x();
            const auto shear = sliding_transfer(std::array{x, x + 1}, unit, a.view(), b.view(), 1);
            EXPECT_NEAR(shear.gap_moment.y(), -1. / 3, 1e-13);
            EXPECT_DOUBLE_EQ(shear.surface_moment.y(), z + 1. / 3);
        }
    }
}

TEST(SlidingTransfer, SlidingTransferResolvesTheSlopeAcrossALargeGap)
{
    // The surface rises by one while the atom stays at fixed height.
    PointFrame a(4, {0, 0, 0x1p54});
    PointFrame b(4, {1, 0, 0x1p54});
    a.heights = b.heights = {0, 1, 0, 1};
    a.force = b.force = Vec3::unit_z();
    const auto result = sliding_transfer(unit, unit, a.view(), b.view(), 1);
    EXPECT_NEAR(result.slip_work, 1, 1e-13);
    EXPECT_NEAR(result.gap_work, -1, 1e-13);

    a.force = b.force = Vec3::unit_x();
    const auto shear = sliding_transfer(unit, unit, a.view(), b.view(), 1);
    EXPECT_NEAR(shear.surface_moment.y(), 0.5, 1e-13);
}

TEST(SlidingTransfer, SlidingTransferPreservesACoupleAfterTranslation)
{
    constexpr double x = 0x1p50;
    constexpr std::array axis{x, x + 1};
    const std::array<Vec3, 2> p{{{x, x + 1, 0}, {x, x, 0}}};
    const std::array<Vec3, 2> f{{{1.1, 0, 0}, {-1.1, 0, 0}}};
    constexpr std::array<double, 4> zero{};
    const SlidingFrame frame{p, f, std::span(zero).first<2>(), zero, zero};
    const auto couple = sliding_transfer(axis, axis, frame, frame, 1);
    EXPECT_NEAR(couple.surface_moment.z(), -1.1, 1e-13);

    PointFrame point(4, p[0]);
    point.force = {1.1, 1.1, 0};
    const auto diagonal = sliding_transfer(axis, axis, point.view(), point.view(), 1);
    EXPECT_NEAR(diagonal.surface_moment.z(), -1.1, 1e-13);
}

TEST(SlidingTransfer, SlidingTransferResolvesCornersWithoutMergingAdjacentEvents)
{
    const double k = std::nextafter(1.0, 0.0);
    const std::array x{-1.0, 0.0, 2.0};
    const std::array y{-k, 0.0, 2 * k};
    PointFrame a(9, {-1, -k, 0});
    PointFrame b(9, {2, 2 * k, 0});
    // The true crossing is 1/3 in both axes even though the two rounded quotients disagree.
    EXPECT_EQ(sliding_transfer(x, y, a.view(), b.view(), 1).events, 1U);
    a.point = {0, 2, 0};
    b.point = {2, 0, 0};
    const std::array regular{0.0, 1.0, 2.0};
    const std::array near{0.0, std::nextafter(1.0, 2.0), 2.0};
    EXPECT_EQ(sliding_transfer(regular, regular, a.view(), b.view(), 1).events, 1U);
    EXPECT_EQ(sliding_transfer(regular, near, a.view(), b.view(), 1).events, 2U);
    EXPECT_EQ(sliding_transfer(near, regular, b.view(), a.view(), 1).events, 2U);
}

TEST(SlidingTransfer, SlidingTransferRejectsUnresolvedEventsAndEndpoints)
{
    const std::array x{-8.0, 1.0, 8.0};
    const std::array y{-8.0, std::nextafter(1.0, 2.0), 8.0};
    PointFrame a(9, {-8, -8, 0});
    PointFrame b(9, {8, 8, 0});
    EXPECT_THROW((void)sliding_transfer(x, y, a.view(), b.view(), 1), std::invalid_argument);
    const std::array axis{-8.0, 0.0, 1.0};
    a.point = {-8, 0, 0};
    b.point = {1e-20, 1, 0};
    EXPECT_THROW((void)sliding_transfer(axis, axis, a.view(), b.view(), 1), std::invalid_argument);
}

TEST(SlidingTransfer, SlidingTransferCountsLoadsAtTheExactCrossing)
{
    const std::array x{0.0, 1.0 / 64, 1.0};
    PointFrame a(6, {0, 0, 0});
    PointFrame b(6, {49.0 / 64, 0, 0});
    a.force = {0, 0, -1};
    // At s=1/49 the endpoint loads cancel if and only if f1=48.
    for (double load : {48.0, std::nextafter(48.0, 0.0), std::nextafter(48.0, 49.0)})
    {
        b.force = {0, 0, load};
        const auto expected = load == 48 ? 0U : 1U;
        EXPECT_EQ(sliding_transfer(x, unit, a.view(), b.view(), 1).loaded_events, expected);
        EXPECT_EQ(sliding_transfer(x, unit, b.view(), a.view(), 1).loaded_events, expected);
    }
}

TEST(SlidingTransfer, SlidingTransferKeepsLocalCoordinatesOnTranslatedAndNarrowCells)
{
    const std::array x{10.0, 10.0 + 1e-7};
    const std::array y{0.0, 5e-8, 1e-7};
    PointFrame a(6, {x.front(), y.front(), 0});
    PointFrame b(6, {x.back(), y.back(), 0});
    const auto path = sliding_transfer(x, y, a.view(), b.view(), 1);
    const std::array share{5, 1, 6, 6, 1, 5};
    for (std::size_t i = 0; i < share.size(); ++i)
        EXPECT_NEAR(path.weights[i], share[i] / 24.0, 1e-13);

    // Unit-height ramp only one ulp wide. Integral of the load 1+x over the rise equals its midpoint value.
    const std::array ramp{0.0, 1.0, std::nextafter(1.0, 2.0), 3.0};
    PointFrame left(8, {0, 0.5, 0});
    PointFrame right(8, {3, 0.5, 0});
    left.heights = right.heights = {0, 0, 1, 1, 0, 0, 1, 1};
    left.force = Vec3::unit_z();
    right.force = {0, 0, 4};
    const auto result = sliding_transfer(ramp, unit, left.view(), right.view(), 1);
    EXPECT_EQ(result.events, 2U);
    EXPECT_NEAR(result.slip_work, 2, 1e-12);
    EXPECT_NEAR(result.gap_work, -2, 1e-12);
    EXPECT_THROW((void)sliding_transfer(ramp, unit, right.view(), left.view(), 1), std::invalid_argument);
}

TEST(SlidingTransfer, SlidingTransferAccumulatesRepeatedLoadedSites)
{
    constexpr std::size_t count = 8192;
    const std::vector<Vec3> points(count, {0.1, 0.2, 0});
    const std::vector<Vec3> forces(count, {12.1, 23.2, 34.3});
    const std::vector<double> rates(count, 0.1);
    const std::array<double, 4> heights{};
    const std::array<double, 4> temperatures{300, 300, 300, 300};
    const SlidingFrame frame{points, forces, rates, heights, temperatures};
    const auto result = sliding_transfer(unit, unit, frame, frame, 1);
    const std::array fractions{0.72, 0.08, 0.18, 0.02};
    for (std::size_t n = 0; n < fractions.size(); ++n)
    {
        EXPECT_NEAR(result.weights[n], fractions[n], 1e-13);
        EXPECT_NEAR(result.heat[n], 0.1 * count * fractions[n], 1e-12);
        EXPECT_NEAR(result.impulse[n].z(), 34.3 * count * fractions[n], 1e-9);
    }
    EXPECT_NEAR(result.thermal_dual, count * 30.0, 1e-9);
}

TEST(SlidingTransfer, SlidingTransferRejectsInvalidFieldsBoundsAndOverflow)
{
    PointFrame a(4, {0, 0, 0});
    PointFrame b(4, {1, 1, 1});
    const double inf = std::numeric_limits<double>::infinity();
    const std::array repeated{0.0, 0.0};
    const std::array overflow{-1e308, 1e308};
    EXPECT_THROW((void)sliding_transfer({}, unit, a.view(), b.view(), 1), std::invalid_argument);
    EXPECT_THROW((void)sliding_transfer(repeated, unit, a.view(), b.view(), 1), std::invalid_argument);
    EXPECT_THROW((void)sliding_transfer(unit, overflow, a.view(), b.view(), 1), std::invalid_argument);
    EXPECT_THROW((void)sliding_transfer(unit, unit, {}, {}, 1), std::invalid_argument);
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), 0), std::invalid_argument);
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), inf), std::invalid_argument);
    auto fields = a.view();
    fields.forces = {};
    EXPECT_THROW((void)sliding_transfer(unit, unit, fields, b.view(), 1), std::invalid_argument);
    b.point.x() = std::nextafter(1.0, 2.0);
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), 1), std::invalid_argument);
    b.point.x() = 1;
    b.temperatures[2] = inf;
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), 1), std::invalid_argument);
    b.temperatures[2] = 0;
    a.rate = b.rate = 1e308;
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), 3), std::invalid_argument);
    b.heights.pop_back();
    EXPECT_THROW((void)sliding_transfer(unit, unit, a.view(), b.view(), 1), std::invalid_argument);
}

} // namespace
