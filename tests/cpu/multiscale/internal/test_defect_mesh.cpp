/// @file tests/cpu/multiscale/internal/test_defect_mesh.cpp
/// @brief Planar disk connectivity and signed anti-plane winding.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/defect_mesh.h"

namespace
{
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::DefectSlip;
using Point = std::array<double, 2>;
using Edge = std::array<int, 2>;
using Face = std::array<int, 3>;
using Points = std::vector<Point>;
using Faces = std::vector<Face>;
const Points triangle{{0, 0}, {1, 0}, {0, 1}};
const Faces single{{0, 1, 2}};
const Points square{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
const Faces halves{{0, 1, 2}, {0, 2, 3}};

TEST(DefectMesh, ConstructorPreservesFaceOrderAndCanonicalIncidence)
{
    const DefectMesh mesh(square, halves);
    EXPECT_TRUE(std::ranges::equal(mesh.points(), square));
    EXPECT_TRUE(std::ranges::equal(mesh.faces(), halves));
    const std::vector<Edge> edges{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {2, 3}};
    ASSERT_TRUE(std::ranges::equal(mesh.edges(), edges));
    ASSERT_TRUE(std::ranges::equal(mesh.face_edges(), Faces{{0, 3, 1}, {1, 4, 2}}));
    EXPECT_TRUE(std::ranges::equal(mesh.neighbors(), Faces{{-1, -1, 1}, {0, -1, -1}}));

    // d1 d0 is identically zero on each vertex basis function.
    for (std::size_t f = 0; f < halves.size(); ++f)
    {
        std::array<int, 4> sum{};
        for (int k = 0; k < 3; ++k)
        {
            const auto [a, b] = edges[mesh.face_edges()[f][k]];
            const int sign = halves[f][k] == a ? 1 : -1;
            sum[a] -= sign;
            sum[b] += sign;
        }
        EXPECT_EQ(sum, (std::array<int, 4>{}));
    }
}

TEST(DefectMesh, ConstructorAcceptsConcavityAndCollinearBoundaryNodesAcrossScales)
{
    const Faces faces{{0, 1, 4}, {1, 2, 3}, {1, 3, 4}, {0, 4, 6}, {4, 5, 6}};
    for (double scale : {1e-240, 1., 1e240})
    {
        Points points{{0, 0}, {1, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
        for (auto& p : points)
            p = {(p[0] + 16) * scale, (p[1] - 64) * scale};
        const DefectMesh mesh(points, faces);
        EXPECT_EQ(mesh.edges().size(), 11U);
        EXPECT_TRUE(std::ranges::equal(mesh.points(), points));
        EXPECT_TRUE(std::ranges::equal(mesh.faces(), faces));
    }
}

TEST(DefectMesh, ConstructorAcceptsAnInteriorVertexWithAClosedFan)
{
    const Points points{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0.25, 0.5}};
    const DefectMesh mesh(points, Faces{{0, 1, 4}, {2, 4, 1}, {4, 2, 3}, {3, 0, 4}});
    EXPECT_TRUE(std::ranges::equal(mesh.neighbors(), Faces{{-1, 1, 3}, {2, 0, -1}, {1, -1, 3}, {-1, 0, 2}}));
}

TEST(DefectMesh, ConstructorRejectsEmptyInvalidOrUnusedRows)
{
    EXPECT_THROW((void)DefectMesh({}, single), std::invalid_argument);
    EXPECT_THROW((void)DefectMesh(triangle, {}), std::invalid_argument);
    EXPECT_THROW((void)DefectMesh(square, single), std::invalid_argument);
    for (const auto& face : Faces{{-1, 1, 2}, {0, 1, 3}, {0, 1, 1}, {0, 0, 0}, {0, 2, 1}})
        EXPECT_THROW((void)DefectMesh(triangle, Faces{face}), std::invalid_argument);
}

TEST(DefectMesh, ConstructorRejectsNonfiniteCoincidentAndUnresolvedNodes)
{
    for (double y : {0., 1e-12, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)DefectMesh(Points{{0, 0}, {1, 0}, {0.5, y}}, single), std::invalid_argument);
    auto points = square;
    points[3] = points[1];
    EXPECT_THROW((void)DefectMesh(points, halves), std::invalid_argument);
}

TEST(DefectMesh, ConstructorRejectsRepeatedFoldedAndNonmanifoldSides)
{
    EXPECT_THROW((void)DefectMesh(triangle, Faces{{0, 1, 2}, {1, 2, 0}}), std::invalid_argument);
    EXPECT_THROW((void)DefectMesh(square, Faces{{0, 1, 2}, {0, 1, 3}}), std::invalid_argument);
    auto points = square;
    points.push_back({0, 0.5});
    EXPECT_THROW((void)DefectMesh(points, Faces{{0, 1, 2}, {0, 2, 3}, {0, 2, 4}}), std::invalid_argument);
}

TEST(DefectMesh, ConstructorRejectsAHoleEvenWhenADisconnectedIslandRestoresTheEulerCount)
{
    Points points{{0, 0}, {3, 0}, {3, 3}, {0, 3}, {1, 1}, {2, 1}, {2, 2}, {1, 2}};
    Faces ring{{0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    EXPECT_THROW((void)DefectMesh(points, ring), std::invalid_argument);
    points.insert(points.end(), {{1.2, 1.2}, {1.8, 1.2}, {1.2, 1.8}});
    ring.push_back({8, 9, 10});
    EXPECT_THROW((void)DefectMesh(points, ring), std::invalid_argument);
}

TEST(DefectMesh, ConstructorRejectsVertexContactAndAnOverlappingFan)
{
    Points points{{0, 0}, {2, 0}, {0, 2}, {-2, 0}, {0, -2}};
    EXPECT_THROW((void)DefectMesh(points, Faces{{0, 1, 2}, {0, 3, 4}}), std::invalid_argument);
    // Every consecutive pair is consistently joined. The last sector
    // crosses, touches or doubles back onto a nonincident boundary side.
    const Faces fan{{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 5}};
    points.emplace_back();
    for (const auto& last : Points{{1, 2}, {1, 1}, {1, 0}, {3, 0}})
    {
        points.back() = last;
        EXPECT_THROW((void)DefectMesh(points, fan), std::invalid_argument);
    }
}

TEST(DefectMesh, EvaluateCountsBothSignsOfOneTurnAndTheUnwoundState)
{
    DefectMesh mesh(triangle, single);
    std::array<DefectSlip, 3> result{};
    std::array<int, 1> charge{};
    for (int sign : {1, -1, 0})
    {
        // A third of a turn per oriented side. Canonical edge 02 is
        // traversed backwards, while 12 crosses the branch cut.
        const double third = sign / 3.;
        mesh.evaluate(std::array{0., third, -third}, result, charge);
        EXPECT_EQ(result[0].slip, 0);
        EXPECT_EQ(result[1].slip, 0);
        EXPECT_EQ(result[2].slip, -sign);
        EXPECT_NEAR(result[0].elastic, third, 1e-15);
        EXPECT_NEAR(result[1].elastic, -third, 1e-15);
        EXPECT_NEAR(result[2].elastic, third, 1e-15);
        EXPECT_EQ(charge[0], sign);
        EXPECT_NEAR(result[0].elastic + result[2].elastic - result[1].elastic, sign, 1e-15);
    }
}

TEST(DefectMesh, EvaluatePreservesOppositeChargesUnderNodeAndFacePermutations)
{
    // Physical phases (0,3/8,-3/8,3/8) wind once around 012 and backwards
    // around 023. Relabel old rows by (3,0,2,1) and exchange the faces.
    const Points points{square[1], square[3], square[2], square[0]};
    DefectMesh mesh(points, Faces{{2, 1, 3}, {0, 2, 3}});
    std::array<DefectSlip, 5> result{};
    std::array<int, 2> charge{};
    mesh.evaluate(std::array{0.375, 0.375, -0.375, 0.}, result, charge);
    EXPECT_EQ(charge, (std::array{-1, 1}));
    const std::array slips{-1, 0, -1, 0, 0};
    const std::array elastic{0.25, -0.375, 0.25, -0.375, 0.375};
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        EXPECT_EQ(result[i].slip, slips[i]);
        EXPECT_EQ(result[i].elastic, elastic[i]);
    }
}

TEST(DefectMesh, EvaluateKeepsSmallFractionsAcrossIndependentWholePeriods)
{
    DefectMesh mesh(triangle, single);
    std::array<DefectSlip, 3> result{};
    std::array<int, 1> charge{};
    for (int shift : {0, -7, 19, (1 << 29) - 1, 1 - (1 << 29)})
    {
        // Adding (0,-s,s) to the nodal phases changes only the whole
        // slips by (-s,s,2s). Direct subtraction can lose the 1e-10 term.
        mesh.evaluate(std::array{1e-10, 0.375 - shift, shift - 0.375}, result, charge);
        EXPECT_EQ(result[0].slip, -shift);
        EXPECT_EQ(result[1].slip, shift);
        EXPECT_EQ(result[2].slip, 2 * shift - 1);
        EXPECT_EQ(result[0].elastic, 0.375 - 1e-10);
        EXPECT_EQ(result[1].elastic, -0.375 - 1e-10);
        EXPECT_EQ(result[2].elastic, 0.25);
        EXPECT_EQ(charge[0], 1);
    }
}

TEST(DefectMesh, EvaluateRejectsBothClosedHalfPeriodGuardsButAcceptsTheNextExteriorValues)
{
    DefectMesh mesh(triangle, single);
    std::array<DefectSlip, 3> result{};
    std::array<int, 1> charge{};
    const auto evaluate = [&](double u) { mesh.evaluate(std::array{0., u, 0.}, result, charge); };
    for (double sign : {-1., 1.})
    {
        EXPECT_THROW(evaluate(sign * (0.5 - 1e-7)), std::invalid_argument);
        EXPECT_THROW(evaluate(sign * (0.5 + 1e-7)), std::invalid_argument);
        for (double half : {0.5, 3.5})
        {
            EXPECT_THROW(evaluate(sign * half), std::invalid_argument);
            for (double side : {-1., 1.})
            {
                const double guard = half + side * 1e-7;
                EXPECT_THROW(evaluate(sign * std::nextafter(guard, half)), std::invalid_argument);
                const double outside = sign * std::nextafter(guard, half + side);
                evaluate(outside);
                const auto expected = sign * (half + side * 0.5);
                EXPECT_EQ(result[0].slip, expected);
                EXPECT_EQ(result[0].elastic, outside - expected);
                EXPECT_EQ(charge[0], 0);
            }
        }
    }
}

TEST(DefectMesh, EvaluateRejectsUnresolvedPhasesAndBadSizesWithoutPublishingPartialResults)
{
    DefectMesh mesh(square, halves);
    std::array<DefectSlip, 5> result{};
    result.fill({17, -2.});
    std::array<int, 2> charge{21, 22};
    std::array phase{0., 0., 0.25, -0.25}; // Only the last edge, 23, is ambiguous.
    EXPECT_THROW(mesh.evaluate(phase, result, charge), std::invalid_argument);
    for (double u : {0x1p29, -0x1p29, std::numeric_limits<double>::max(), std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
    {
        phase[3] = u;
        EXPECT_THROW(mesh.evaluate(phase, result, charge), std::invalid_argument);
    }
    phase[3] = 0.;
    EXPECT_THROW(mesh.evaluate({}, result, charge), std::invalid_argument);
    EXPECT_THROW(mesh.evaluate(phase, {}, charge), std::invalid_argument);
    EXPECT_THROW(mesh.evaluate(phase, result, {}), std::invalid_argument);
    for (const auto& edge : result)
    {
        EXPECT_EQ(edge.slip, 17);
        EXPECT_EQ(edge.elastic, -2.);
    }
    EXPECT_EQ(charge, (std::array{21, 22}));
    mesh.evaluate(phase, result, charge);
    EXPECT_EQ(charge, (std::array{0, 0}));
    EXPECT_EQ(result.back().elastic, -0.25);
}
} // namespace
