/// @file tests/cpu/electronic/test_k_points.cpp
/// @brief Unit tests of cpu/electronic/k_points.h.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/electronic/k_points.h"

using ATV::cpu::electronic::sample_kpoints;
using ATV::electronic::KPointList;
using ATV::electronic::MonkhorstPack;

TEST(KPoints, SampleKpointsPreservesExplicitOrderAndWeights)
{
    const std::vector<std::array<double, 3>> points{{0, 0, 0.25}, {0, 0, -0.25}};
    const std::vector<double> weights{0.3, 0.7};
    const auto explicit_points = sample_kpoints(KPointList{points, weights});
    ASSERT_EQ(explicit_points.size(), 2u);
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        EXPECT_EQ(explicit_points[i].frac[2], points[i][2]);
        EXPECT_EQ(explicit_points[i].weight, weights[i]);
    }
}

TEST(KPoints, SampleKpointsSamplesMeshWithoutExplicitPoints)
{
    const std::array mesh{1, 1, 2};
    EXPECT_EQ(sample_kpoints(MonkhorstPack{mesh, false, true}).size(), 1u);
    EXPECT_EQ(sample_kpoints(MonkhorstPack{mesh, false, false}).size(), 2u);
}

TEST(KPoints, SampleKpointsRejectsInvalidExplicitWeights)
{
    const std::vector<std::array<double, 3>> points{{0, 0, 0.25}, {0, 0, -0.25}};
    EXPECT_THROW(sample_kpoints(KPointList{points, {0.3, -0.3}}), std::invalid_argument);
}

TEST(KPoints, SampleKpointsCentersEvenAxesOnGammaAndKeepsOddAxes)
{
    const std::array mesh{2, 1, 3};
    const auto full = sample_kpoints(MonkhorstPack{mesh, true, false});
    ASSERT_EQ(full.size(), 6u);
    for (std::size_t i = 0; i < full.size(); ++i)
    {
        EXPECT_DOUBLE_EQ(full[i].frac[0], i < 3 ? 0.0 : 0.5);
        EXPECT_DOUBLE_EQ(full[i].frac[1], 0);
        EXPECT_DOUBLE_EQ(full[i].frac[2], (static_cast<int>(i % 3) - 1) / 3.0);
        EXPECT_DOUBLE_EQ(full[i].weight, 1.0 / 6);
    }
    const auto standard = sample_kpoints(MonkhorstPack{mesh, false, false});
    EXPECT_DOUBLE_EQ(standard.front().frac[0], -0.25);
    EXPECT_DOUBLE_EQ(standard.back().frac[0], 0.25);
}

TEST(KPoints, SampleKpointsKeepsGammaAndZoneBoundaryWeightsUnderTimeReversal)
{
    const std::array mesh{1, 1, 4};
    const auto folded = sample_kpoints(MonkhorstPack{mesh, true, true});
    ASSERT_EQ(folded.size(), 3u);
    for (const auto& k : folded)
        EXPECT_DOUBLE_EQ(k.weight, std::abs(k.frac[2]) == 0.25 ? 0.5 : 0.25);
    EXPECT_DOUBLE_EQ(folded[0].frac[2], -0.25);
    EXPECT_DOUBLE_EQ(folded[1].frac[2], 0);
    EXPECT_DOUBLE_EQ(folded[2].frac[2], 0.5);
}

TEST(KPoints, SampleKpointsRejectsListsWithoutOneWeightPerPoint)
{
    EXPECT_THROW(sample_kpoints(KPointList{}), std::invalid_argument);
    EXPECT_THROW(sample_kpoints(KPointList{{{0.25, 0, 0}}, {}}), std::invalid_argument);
    EXPECT_THROW(sample_kpoints(MonkhorstPack{{2, 0, 2}}), std::invalid_argument);
}

TEST(KPoints, SampleKpointsNormalizesExplicitWeightsByTheirTotal)
{
    const std::vector<std::array<double, 3>> points{{0, 0, 0}, {0, 0, 0.5}};
    const double large = std::numeric_limits<double>::max();
    for (const auto& weights : std::vector<std::vector<double>>{{1.0, 3.0}, {0.25, 0.75}, {large / 3, large}})
    {
        const auto sampled = sample_kpoints(KPointList{points, weights});
        ASSERT_EQ(sampled.size(), 2u);
        EXPECT_DOUBLE_EQ(sampled[0].weight, 0.25);
        EXPECT_DOUBLE_EQ(sampled[1].weight, 0.75);
        EXPECT_DOUBLE_EQ(sampled[1].frac[2], 0.5);
    }
    EXPECT_THROW(sample_kpoints(KPointList{points, {std::numeric_limits<double>::infinity(), 1.0}}),
                 std::invalid_argument);
}

TEST(KPoints, SampleKpointsKeepsPointsWithZeroAndSignedWeights)
{
    const std::vector<std::array<double, 3>> points{{0, 0, 0}, {0, 0, 0.5}};
    for (const auto& weights : std::vector<std::vector<double>>{{0.0, 1.0}, {-1.0, 3.0}, {-2.0, -6.0}})
    {
        const auto sampled = sample_kpoints(KPointList{points, weights});
        ASSERT_EQ(sampled.size(), points.size());
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            EXPECT_DOUBLE_EQ(sampled[i].frac[2], points[i][2]);
            EXPECT_DOUBLE_EQ(sampled[i].weight, weights[i] / (weights[0] + weights[1]));
        }
    }
    EXPECT_THROW(sample_kpoints(KPointList{points, {0.0, 0.0}}), std::invalid_argument);
    EXPECT_THROW(sample_kpoints(KPointList{points, {-1.0, 1.0}}), std::invalid_argument);
}

TEST(KPoints, SampleKpointsFoldsIndependentHalfStepsInFirstEncounterOrder)
{
    // QE 7.6, K_POINTS automatic 2 2 3 0 0 0 and 2 2 3 1 0 1, nosym,
    // noinv on/off. XML k_point in reciprocal fractions modulo G,
    // weights divided by their spin sum. Third axis varies fastest.
    for (const bool fold : {false, true})
    {
        for (const int shift : {0, 1})
        {
            const auto points = sample_kpoints(MonkhorstPack{{2, 2, 3}, false, fold, std::array{shift, 0, shift}});
            const std::array z = shift ? std::array{1. / 6, .5, -1. / 6} : std::array{0., 1. / 3, -1. / 3};
            const std::size_t nz = fold && !shift ? 2 : 3;
            ASSERT_EQ(points.size(), fold ? (shift ? 6u : 8u) : 12u);
            double total = 0;
            for (std::size_t i = 0; i < points.size(); ++i)
            {
                const auto& p = points[i];
                EXPECT_NEAR(p.frac[0], shift ? (i < 6 ? .25 : -.25) : (i < 2 * nz ? 0 : .5), 1e-12);
                EXPECT_NEAR(p.frac[1], (i / nz) % 2 == 0 ? 0 : .5, 1e-12);
                EXPECT_NEAR(p.frac[2], z[i % nz], 1e-12);
                EXPECT_NEAR(p.weight, fold && (shift || i % nz != 0) ? 1. / 6 : 1. / 12, 1e-12);
                total += p.weight;
            }
            EXPECT_NEAR(total, 1., 1e-12);
        }
    }
}

TEST(KPoints, SampleKpointsKeepsShiftedSingletonAtZoneBoundary)
{
    for (int d = 0; d < 3; ++d)
    {
        std::array flags{0, 0, 0};
        flags[d] = 1;
        const MonkhorstPack mesh{{1, 1, 1}, false, true, flags};
        EXPECT_FALSE(mesh.is_gamma_only());
        const auto points = sample_kpoints(mesh);
        ASSERT_EQ(points.size(), 1u);
        EXPECT_EQ(points.front().weight, 1.);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_EQ(points.front().frac[axis], axis == d ? .5 : 0.);
    }
}

TEST(KPoints, SampleKpointsRejectsConflictingOrInvalidOffsetsAndExcessPointCounts)
{
    for (int flag : {-1, 2})
    {
        EXPECT_THROW(sample_kpoints(MonkhorstPack{{1, 2, 3}, false, true, std::array{0, flag, 0}}),
                     std::invalid_argument);
    }
    EXPECT_THROW(sample_kpoints(MonkhorstPack{{1, 2, 3}, true, false, std::array{0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW(sample_kpoints(MonkhorstPack{{std::numeric_limits<int>::max(), 2, 2}}), std::invalid_argument);
}

TEST(KPoints, SampleKpointsRetainsSmallWeightBetweenCancellingTerms)
{
    // Exact sum = 1 even when the unit term is below the accumulator spacing.
    const KPointList list{{{0, 0, 0}, {.25, 0, 0}, {.5, 0, 0}}, {1e40, 1., -1e40}};
    const auto points = sample_kpoints(list);
    EXPECT_DOUBLE_EQ(points[1].weight, 1.);
}
