/// @file tests/cpu/multiscale/internal/test_defect_transfer.cpp
/// @brief Analytic circulation, centroid moments and Whitney correction on planar disks.
#include "atomiverse/cpu/multiscale/internal/defect_transfer.h"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::DefectMoment;
using ATV::cpu::multiscale::internal::DefectSlip;
using ATV::cpu::multiscale::internal::DefectTransfer;
using Point = std::array<double, 2>;
using Face = std::array<int, 3>;
constexpr std::array triangle{Point{0, 0}, Point{3, 0}, Point{0, 3}};
constexpr std::array<Face, 1> single{Face{0, 1, 2}};
constexpr std::array turn{DefectSlip{0, .375}, DefectSlip{0, -.375}, DefectSlip{-1, .25}};
constexpr std::array square{Point{0, 0}, Point{1, 0}, Point{1, 1}, Point{0, 1}};
constexpr std::array halves{Face{0, 1, 2}, Face{0, 2, 3}};
constexpr std::array flipped{Face{0, 1, 3}, Face{1, 2, 3}};

TEST(DefectTransfer, ConstructorRejectsDisksWithDifferentBoundaries)
{
    auto shifted = triangle;
    shifted[1][0] -= 0x1p-36;
    const DefectMesh source(triangle, single);
    EXPECT_THROW((void)DefectTransfer(source, DefectMesh(shifted, single)), std::invalid_argument);
}

TEST(DefectTransfer, ConstructorValidatesLocalCoresAndReactionBudget)
{
    const DefectMesh disk{square, halves};
    for (const auto& ids : {std::array{-1, 0}, std::array{0, 2}, std::array{1, 1}})
        EXPECT_THROW((void)DefectTransfer(disk, disk, ids, .25), std::invalid_argument);
    EXPECT_THROW((void)DefectTransfer(disk, disk, {}, .25), std::invalid_argument);
    for (double budget : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)DefectTransfer(disk, disk, std::array{1}, budget), std::invalid_argument);
    const DefectTransfer global{disk, disk};
    EXPECT_THROW((void)global.local_correction(0), std::invalid_argument);
}

TEST(DefectTransfer, ConstructorRequiresARepresentableLocalSquaredNorm)
{
    // Moving the center to (d,0) transfers fraction d of face 1 to
    // face 0. Its one-spoke closed correction costs (2/3 + O(d)) d².
    constexpr std::array points{Point{-1, 0}, Point{0, -1}, Point{1, 0}, Point{0, 1}, Point{0, 0}};
    constexpr std::array fan{Face{0, 1, 4}, Face{1, 2, 4}, Face{2, 3, 4}, Face{3, 0, 4}};
    const DefectMesh source(points, fan);
    auto shifted = points;
    shifted.back()[0] = 0x1p-600;
    EXPECT_THROW((void)DefectTransfer(source, DefectMesh(shifted, fan), std::array{1}, 1), std::invalid_argument);
    constexpr double d = 0x1p-510;
    shifted.back()[0] = d;
    const DefectTransfer local(source, DefectMesh(shifted, fan), std::array{1}, 1);
    const auto& column = local.local_correction(1);
    EXPECT_EQ(column.selected.cost_exponent, 0);
    EXPECT_NEAR(column.selected.cost / d / d, 2. / 3, 1e-12);
}

TEST(DefectTransfer, TransferReusesTheSelectedLocalLiftForEitherSign)
{
    constexpr std::array points{square[0], square[1], square[2], square[3], Point{.5, .5}};
    constexpr std::array fan{Face{0, 1, 4}, Face{1, 2, 4}, Face{2, 3, 4}, Face{3, 0, 4}};
    DefectMesh source{square, halves};
    std::array<DefectSlip, 5> slip{};
    std::array<int, 2> charge{};
    std::array<double, 8> edges{};
    std::array<DefectMoment, 4> moments{};
    // Face 012 splits equally over 014 and 124. The local lift adds 1/2 on 14.
    // Freeing the other spokes subtracts 1/8 on all four, so the squared
    // norm drops by 4*(1/8)^2 from 1/6 to 5/48. The reaction norm is 1/4.
    for (double budget : {.3, .125})
    {
        DefectTransfer map{source, DefectMesh(points, fan), std::array{0}, budget};
        const auto& column = map.local_correction(0);
        EXPECT_EQ(column.radius, budget > .25 ? 0U : 1U);
        EXPECT_EQ(column.probe, 1U);
        EXPECT_THROW((void)map.local_correction(1), std::invalid_argument);
        for (int sign : {1, -1, 0})
        {
            source.evaluate(std::array{0., .375 * sign, -.375 * sign, 0.}, slip, charge);
            const double cost = map.transfer(slip, charge, edges, moments);
            EXPECT_NEAR(cost, sign == 0 ? 0. : (budget > .25 ? 1. / 6 : 5. / 48), 1e-12);
            const double d = budget > .25 ? 0. : .125;
            const std::array expected{.375, 0., -.1875 - d, .25, .4375 - d, .375, .1875 - d, -.1875 - d};
            for (std::size_t e = 0; e < edges.size(); ++e)
                EXPECT_NEAR(edges[e], sign * expected[e], 1e-12);
            EXPECT_EQ(moments[0].charge, sign);
            EXPECT_EQ(moments[0].count, sign == 0 ? 0 : 1);
            for (double value : moments[0].dipole)
                EXPECT_NEAR(value, sign / 6., 1e-12);
        }
    }
}

TEST(DefectTransfer, TransferRejectsUnpreparedOrMultipleCoresBeforePublishing)
{
    DefectMesh disk{square, halves};
    DefectTransfer map{disk, disk, std::array{0}, .125};
    std::array<DefectSlip, 5> slip{};
    std::array<int, 2> charge{};
    std::array edges{1., 2., 3., 4., 5.};
    std::array moments{DefectMoment{6, 7, {8., 9.}}, DefectMoment{}};
    for (const auto& phase : {std::array{0., 0., .375, -.375}, std::array{0., .375, -.25, .375}})
    {
        disk.evaluate(phase, slip, charge);
        EXPECT_THROW((void)map.transfer(slip, charge, edges, moments), std::invalid_argument);
        EXPECT_EQ(edges, (std::array{1., 2., 3., 4., 5.}));
        EXPECT_EQ(moments[0].charge, 6);
        EXPECT_EQ(moments[0].count, 7);
        EXPECT_EQ(moments[0].dipole, (Point{8., 9.}));
    }
    disk.evaluate(std::array{0., .375, -.375, 0.}, slip, charge);
    EXPECT_EQ(map.transfer(slip, charge, edges, moments), 0);
    EXPECT_EQ(moments[0].charge, 1);
    EXPECT_EQ(moments[1].count, 0);
}

TEST(DefectTransfer, TransferPreservesCanonicalEdgesOnTheSameDisk)
{
    DefectTransfer map{DefectMesh(triangle, single), DefectMesh(triangle, std::array<Face, 1>{Face{2, 0, 1}})};
    std::array<double, 3> edges{};
    std::array<DefectMoment, 1> moments{};
    // The source winding is +1 along 01, 12, 20, with the whole jump on 12.
    EXPECT_EQ(map.transfer(turn, std::array{1}, edges, moments), 0);
    EXPECT_EQ(edges, (std::array{.375, -.375, .25}));
    EXPECT_EQ(moments[0].charge, 1);
    EXPECT_EQ(moments[0].count, 1);
    EXPECT_EQ(moments[0].dipole, Point{});
}

TEST(DefectTransfer, TransferLeavesACompatibleGradientUncorrectedAcrossADiagonalFlip)
{
    // Elastic potential (0, 1/4, 1/8, -1/8) plus arbitrary whole shifts (0, 3, -4, 1).
    constexpr std::array<DefectSlip, 5> slip{{{3, .25}, {-4, .125}, {1, -.125}, {-7, -.125}, {5, -.25}}};
    DefectTransfer map{DefectMesh(square, halves), DefectMesh(square, flipped)};
    std::array<double, 5> edges{};
    std::array<DefectMoment, 2> moments{};
    EXPECT_EQ(map.transfer(slip, std::array{0, 0}, edges, moments), 0);
    EXPECT_EQ(edges, (std::array{.25, -.125, -.125, -.375, -.25}));
    for (const auto& moment : moments)
    {
        EXPECT_EQ(moment.charge, 0);
        EXPECT_EQ(moment.count, 0);
        EXPECT_EQ(moment.dipole, Point{});
    }
}

TEST(DefectTransfer, TransferKeepsTheDipoleOfOppositeChargesAssignedToOneFace)
{
    // Both source centroids lie on 13. Their difference is (1/3,-1/3).
    // The two half-area columns cancel, so no edge correction is necessary.
    constexpr std::array<DefectSlip, 5> pair{{{0, .375}, {0, -.25}, {0, .375}, {-1, .375}, {1, -.375}}};
    for (double unit : {0x1p-550, 1., 0x1p550})
    {
        auto points = square;
        for (auto& p : points)
            p = {(p[0] + 0x1p50) * unit, p[1] * unit};
        DefectTransfer map{DefectMesh(points, halves), DefectMesh(points, flipped)};
        std::array<double, 5> edges{};
        std::array<DefectMoment, 2> moments{};
        EXPECT_EQ(map.transfer(pair, std::array{1, -1}, edges, moments), 0);
        EXPECT_EQ(edges, (std::array{.375, .375, .375, 0., -.375}));
        EXPECT_EQ(moments[0].charge, 0);
        EXPECT_EQ(moments[0].count, 2);
        EXPECT_NEAR(moments[0].dipole[0] / unit, 1. / 3, 1e-12);
        EXPECT_NEAR(moments[0].dipole[1] / unit, -1. / 3, 1e-12);
        EXPECT_EQ(moments[1].count, 0);
        EXPECT_EQ(moments[1].dipole, Point{});
    }
}

TEST(DefectTransfer, TransferMinimizesWhitneyEnergyAtAnInteriorVertex)
{
    constexpr std::array points{triangle[0], triangle[1], triangle[2], Point{1, 1}};
    constexpr std::array fan{Face{0, 1, 3}, Face{1, 2, 3}, Face{2, 0, 3}};
    DefectTransfer map{DefectMesh(triangle, single), DefectMesh(points, fan)};
    std::array<double, 6> edges{};
    std::array<DefectMoment, 3> moments{};
    // The centroid belongs to 013. Midpoint integration gives uncorrected
    // spokes (0,-1/24,1/24). A correction (-1/3,1/3,0) + t(1,1,1)
    // has squared norm 11/54 + t/3 + 6t², minimized at t = -1/36.
    EXPECT_NEAR(map.transfer(turn, std::array{1}, edges, moments), 43. / 216, 1e-12);
    constexpr std::array expected{.375, -.375, -13. / 36, .25, 19. / 72, 1. / 72};
    for (std::size_t i = 0; i < edges.size(); ++i)
        EXPECT_NEAR(edges[i], expected[i], 1e-12);
    EXPECT_EQ(moments[0].charge, 1);
    EXPECT_NEAR(moments[0].dipole[0], -1. / 3, 1e-12);
    EXPECT_NEAR(moments[0].dipole[1], 2. / 3, 1e-12);
}

TEST(DefectTransfer, TransferKeepsMultipleTurnsAndMixedFaceChargesWithoutWrapping)
{
    constexpr std::array points{Point{0, 0},  Point{1, 0}, Point{1, .5},   Point{1, 1},
                                Point{.5, 1}, Point{0, 1}, Point{.25, .25}};
    constexpr std::array fan{Face{0, 1, 6}, Face{1, 2, 6}, Face{2, 3, 6}, Face{3, 4, 6}, Face{4, 5, 6}, Face{5, 0, 6}};
    // Nodal phases in eighths are (0,3,-3,3,3,-3,0). The two positive
    // centroids lie on 13. Half of each positive face crosses to 123,
    // while 1/6 of the negative face crosses to 013. Thus x13 = 7/6
    // and the two unit right triangles give M_13,13 = 1/3.
    constexpr std::array<DefectSlip, 12> slip{{{0, .375},
                                               {0, -.375},
                                               {0, 0},
                                               {-1, .25},
                                               {0, -.375},
                                               {1, -.25},
                                               {0, .375},
                                               {0, 0},
                                               {0, -.375},
                                               {-1, .25},
                                               {0, -.375},
                                               {0, .375}}};
    DefectTransfer map{DefectMesh(points, fan), DefectMesh(square, flipped)};
    std::array<double, 5> edges{};
    std::array<DefectMoment, 2> moments{};
    EXPECT_NEAR(map.transfer(slip, std::array{0, 1, -1, 0, 1, 0}, edges, moments), 49. / 108, 1e-12);
    constexpr std::array expected{.375, -.375, 0., 1.25, .25};
    for (std::size_t i = 0; i < edges.size(); ++i)
        EXPECT_NEAR(edges[i], expected[i], 1e-12);
    EXPECT_EQ(moments[0].charge, 2);
    EXPECT_EQ(moments[0].count, 2);
    EXPECT_EQ(moments[1].charge, -1);
    EXPECT_EQ(moments[1].count, 1);
    EXPECT_NEAR(moments[0].dipole[0], 1. / 3, 1e-12);
    EXPECT_NEAR(moments[0].dipole[1], 1. / 3, 1e-12);
    EXPECT_NEAR(moments[1].dipole[0], -1. / 12, 1e-12);
    EXPECT_NEAR(moments[1].dipole[1], 1. / 12, 1e-12);
}

TEST(DefectTransfer, TransferRejectsInvalidInputsBeforeWritingAndRemainsReusable)
{
    DefectTransfer map{DefectMesh(triangle, single), DefectMesh(triangle, single)};
    constexpr std::array initial{4., 5., 6.};
    auto edges = initial;
    std::array moments{DefectMoment{7, 8, {9., 10.}}};
    constexpr std::array charge{1};
    EXPECT_THROW((void)map.transfer({}, charge, edges, moments), std::invalid_argument);
    EXPECT_THROW((void)map.transfer(turn, {}, edges, moments), std::invalid_argument);
    EXPECT_THROW((void)map.transfer(turn, charge, {}, moments), std::invalid_argument);
    EXPECT_THROW((void)map.transfer(turn, charge, edges, {}), std::invalid_argument);
    for (int q : {-1, 0, 2, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        EXPECT_THROW((void)map.transfer(turn, std::array{q}, edges, moments), std::invalid_argument);

    auto bad = turn;
    bad[2].slip = 1;
    EXPECT_THROW((void)map.transfer(bad, charge, edges, moments), std::invalid_argument);
    bad = turn;
    for (double beta : {.25 + 2e-11, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        bad[2].elastic = beta;
        EXPECT_THROW((void)map.transfer(bad, charge, edges, moments), std::invalid_argument);
    }
    // The following invalid inputs have zero curl, so the range checks must stand on their own.
    constexpr std::int64_t limit = 1LL << 30;
    for (auto value : std::array{limit, -limit, limit + 1, -limit - 1, std::numeric_limits<std::int64_t>::min(),
                                 std::numeric_limits<std::int64_t>::max()})
    {
        bad = {DefectSlip{value, 0}, DefectSlip{value, 0}, DefectSlip{0, 0}};
        EXPECT_THROW((void)map.transfer(bad, std::array{0}, edges, moments), std::invalid_argument);
    }
    bad = {DefectSlip{0, .5 - 1e-7}, DefectSlip{0, .5 - 1e-7}, DefectSlip{0, 0}};
    EXPECT_THROW((void)map.transfer(bad, std::array{0}, edges, moments), std::invalid_argument);
    EXPECT_EQ(edges, initial);
    EXPECT_EQ(moments[0].charge, 7);
    EXPECT_EQ(moments[0].count, 8);
    EXPECT_EQ(moments[0].dipole, (Point{9., 10.}));

    // A small *inward* elastic remainder is valid at either end of the slip range.
    for (int sign : {-1, 1})
    {
        const DefectSlip valid{sign * limit, -sign * 0x1p-23};
        EXPECT_EQ(map.transfer(std::array{valid, valid, DefectSlip{0, 0}}, std::array{0}, edges, moments), 0);
        EXPECT_EQ(edges, (std::array{valid.elastic, valid.elastic, 0.}));
        EXPECT_EQ(moments[0].count, 0);
    }
}

TEST(DefectTransfer, TransferRejectsExcessTargetCirculationBeforePublishingEitherOutput)
{
    // Twelve individually admissible residuals give 1.08e-10 on one coarse triangle.
    constexpr std::array points{Point{0, 0}, Point{1, 0}, Point{2, 0}, Point{3, 0}, Point{4, 0},
                                Point{3, 1}, Point{2, 2}, Point{1, 3}, Point{0, 4}, Point{0, 3},
                                Point{0, 2}, Point{0, 1}, Point{1, 1}};
    std::array<Face, 12> fan{};
    for (int i = 0; i < 12; ++i)
        fan[i] = {i, (i + 1) % 12, 12};
    const DefectMesh source(points, fan);
    DefectTransfer map{source, DefectMesh(std::array{points[0], points[4], points[8]}, single)};
    std::array<DefectSlip, 24> slip{};
    for (std::size_t i = 0; i < slip.size(); ++i)
    {
        const auto [a, b] = source.edges()[i];
        if (b != 12)
            slip[i].elastic = a == 0 && b == 11 ? -9e-12 : 9e-12;
    }
    std::array edges{4., 5., 6.};
    std::array moments{DefectMoment{7, 8, {9., 10.}}};
    const std::array<int, 12> charge{};
    EXPECT_THROW((void)map.transfer(slip, charge, edges, moments), std::invalid_argument);
    EXPECT_EQ(edges, (std::array{4., 5., 6.}));
    EXPECT_EQ(moments[0].charge, 7);
    EXPECT_EQ(moments[0].count, 8);
    EXPECT_EQ(moments[0].dipole, (Point{9., 10.}));
    slip.fill({});
    EXPECT_EQ(map.transfer(slip, charge, edges, moments), 0);
    EXPECT_EQ(edges, (std::array<double, 3>{}));
    EXPECT_EQ(moments[0].count, 0);
}

TEST(DefectTransfer, TransferRejectsAnOverflowingDipoleAndRetainsSmallerMoments)
{
    // The five +1 cores have x offsets (79+2i)/192 times the length
    // unit, i = 2,5,8,11,14. Their sum exceeds twice that unit.
    constexpr double unit = 0x1p1023;
    std::array<Point, 20> points{};
    std::array<double, 20> phase{};
    for (int i = 1; i <= 17; ++i)
    {
        points[i] = {(47 + i) / 64. * unit, 0};
        phase[i] = std::array{0., .375, -.375}[(i - 1) % 3];
    }
    points[18] = {0, unit};
    points[19] = {.75 * unit, .125 * unit};
    std::array<Face, 19> fan{};
    for (int i = 0; i < 19; ++i)
        fan[i] = {i, (i + 1) % 19, 19};
    DefectMesh source(points, fan);
    DefectTransfer map{source, DefectMesh(std::array{points[0], points[17], points[18]}, single)};
    std::array<DefectSlip, 38> slip{};
    std::array<int, 19> charge{};
    source.evaluate(phase, slip, charge);
    std::array edges{4., 5., 6.};
    std::array moments{DefectMoment{7, 8, {9., 10.}}};
    EXPECT_THROW((void)map.transfer(slip, charge, edges, moments), std::invalid_argument);
    EXPECT_EQ(edges, (std::array{4., 5., 6.}));
    EXPECT_EQ(moments[0].charge, 7);
    EXPECT_EQ(moments[0].count, 8);
    EXPECT_EQ(moments[0].dipole, (Point{9., 10.}));

    // Keep only the first core. Its dipole fits even though the vertices
    // of the source triangle have an unrepresentable sum of x coordinates.
    phase.fill(0);
    phase[2] = .375;
    phase[3] = -.375;
    source.evaluate(phase, slip, charge);
    EXPECT_EQ(map.transfer(slip, charge, edges, moments), 0);
    EXPECT_EQ(edges, (std::array{1., 0., 0.}));
    EXPECT_EQ(moments[0].charge, 1);
    EXPECT_EQ(moments[0].count, 1);
    EXPECT_NEAR(moments[0].dipole[0] / unit, 83. / 192, 1e-12);
    EXPECT_NEAR(moments[0].dipole[1] / unit, -7. / 24, 1e-12);
}
} // namespace
