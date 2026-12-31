/// @file tests/cpu/multiscale/internal/test_defect_overlay.cpp
/// @brief Analytic P1, Whitney and area integrals on planar disks.
#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/defect_overlay.h"
#include "extended_precision.h"

namespace
{
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::DefectOverlay;
using ATV::cpu::multiscale::internal::DefectWeight;
using Points = std::vector<std::array<double, 2>>;
using Faces = std::vector<std::array<int, 3>>;
const Points triangle{{0, 0}, {1, 0}, {0, 1}};
const Faces single{{0, 1, 2}};
const Points square{{0, 0}, {1, 0}, {1, 1}, {0, 1}};
const Faces halves{{0, 1, 2}, {0, 2, 3}}, flipped{{0, 1, 3}, {1, 2, 3}};
const Faces fan{{0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};

void expect_weights(std::span<const DefectWeight> actual, const std::vector<DefectWeight>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(actual[i].row, expected[i].row);
        EXPECT_NEAR(actual[i].weight, expected[i].weight, 1e-12);
    }
}

TEST(DefectOverlay, ConstructorRejectsChangedBoundariesIncludingEqualAreas)
{
    const DefectMesh source(triangle, single);
    constexpr double h = 1 - 0x1p-36;
    for (const auto& points :
         {Points{{0, 0}, {h, 0}, {0, h}}, Points{{0, 0}, {1, 0}, {1, 1}}, Points{{1, 0}, {2, 0}, {1, 1}}})
    {
        const DefectMesh target(points, single);
        EXPECT_THROW((void)DefectOverlay(source, target), std::invalid_argument);
        EXPECT_THROW((void)DefectOverlay(target, source), std::invalid_argument);
    }
}

TEST(DefectOverlay, NodeReproducesAffineFieldsOnSidesAndInside)
{
    const Points points{{0, 0}, {1, 0}, {0, 1}, {0.75, 0.25}, {0.125, 0.5}};
    const Faces faces{{0, 1, 4}, {1, 3, 4}, {3, 2, 4}, {2, 0, 4}};
    const DefectOverlay map(DefectMesh(triangle, single), DefectMesh(points, faces));
    // Barycentric coordinates on the reference triangle are (1-x-y, x, y).
    expect_weights(map.node(3), {{1, 0.75}, {2, 0.25}});
    expect_weights(map.node(4), {{0, 0.375}, {1, 0.125}, {2, 0.5}});
    EXPECT_THROW((void)map.node(5), std::out_of_range);
}

TEST(DefectOverlay, EdgeIntegratesBothOrientedHalvesOfTheOtherDiagonal)
{
    // Each half runs between a corner and the midpoint of 02. In source
    // order 01,02,03,12,23 the two endpoint wedges sum to (-1,0,1,1,1)/2.
    const DefectOverlay map(DefectMesh(square, halves), DefectMesh(square, flipped));
    expect_weights(map.edge(3), {{0, -0.5}, {2, 0.5}, {3, 0.5}, {4, 0.5}});
    EXPECT_THROW((void)map.edge(5), std::out_of_range);
}

TEST(DefectOverlay, EdgeCountsEachSharedSegmentOnceThroughAVertex)
{
    Points points = square;
    points.push_back({0.5, 0.5});
    const DefectOverlay map(DefectMesh(points, fan), DefectMesh(square, flipped));
    // Target 13 follows source 14, then 43 against canonical 34.
    expect_weights(map.edge(3), {{4, 1}, {7, -1}});
    expect_weights(map.edge(0), {{0, 1}});
}

TEST(DefectOverlay, EdgePreservesAWholeShortSideAtEitherEndpoint)
{
    const Points points{{1, 0}, {0, 0}, {0, -1}, {1e-10, 0}};
    const DefectMesh source(points, Faces{{0, 3, 2}, {3, 1, 2}});
    const DefectOverlay forward(source, DefectMesh(Points{points[0], points[1], points[2]}, single));
    const DefectOverlay reverse(source, DefectMesh(Points{points[1], points[0], points[2]}, Faces{{1, 0, 2}}));
    // The integral along each full source segment is +/-1 regardless of its length.
    expect_weights(forward.edge(0), {{1, 1}, {3, -1}});
    expect_weights(reverse.edge(0), {{1, -1}, {3, 1}});
}

TEST(DefectOverlay, EdgeResolvesNearlyParallelCrossings)
{
    const Faces strip{{0, 1, 4}, {0, 4, 3}, {4, 1, 5}, {4, 5, 3}, {5, 1, 2}, {5, 2, 3}};
    Points points = square;
    points.push_back({0.2, 0.3});
    points.push_back({0.75, 0.85});
    const DefectMesh source(points, strip);
    // Target 45 crosses source 45 at t = 1/4. The Whitney interpolant
    // reproduces x dy - y dx, with integral x_i y_j - y_i x_j on each edge.
    points[4][1] += 0x1p-42;
    points[5][1] -= 3 * 0x1p-42;
    const DefectOverlay map(source, DefectMesh(points, strip));
    double value = 0;
    for (const auto& [row, weight] : map.edge(10))
    {
        const auto [i, j] = source.edges()[row];
        const auto& a = source.points()[i];
        const auto& b = source.points()[j];
        value += weight * (a[0] * b[1] - a[1] * b[0]);
    }
    EXPECT_NEAR(value, points[4][0] * points[5][1] - points[4][1] * points[5][0], 1e-12);
}

TEST(DefectOverlay, FaceBisectsEachSourceTriangleAcrossScales)
{
    for (const double scale : {0x1p-550, 1., 0x1p550})
    {
        Points points = square;
        for (auto& p : points)
            p = {p[0] * scale, p[1] * scale};
        const DefectOverlay map(DefectMesh(points, halves), DefectMesh(points, flipped));
        // Both source triangles are divided by a median.
        for (int i : {0, 1})
            expect_weights(map.face(i), {{0, 0.5}, {1, 0.5}});
        EXPECT_THROW((void)map.face(2), std::out_of_range);
    }
}

TEST(DefectOverlay, FaceSplitsASmallInteriorTriangleAcrossALongSide)
{
    const Points outer{{1, 1}, {-1, 1}, {-1, -1}, {1, -1}};
    Points points = outer;
    Faces faces;
    // Three nested rings keep the triangles resolved while putting the
    // central square well below the spacing of parameters near 1/2.
    for (double h : {0x1p-24, 0x1p-48, 0x1p-72})
    {
        const int start = static_cast<int>(points.size()) - 4;
        for (int i = 0; i < 4; ++i)
        {
            const int a = start + i;
            const int b = start + (i + 1) % 4;
            points.push_back({h * outer[i][0], h * outer[i][1]});
            faces.push_back({a, b, b + 4});
            faces.push_back({a, b + 4, a + 4});
        }
    }
    faces.insert(faces.end(), {{12, 13, 14}, {12, 14, 15}});
    Points target = outer;
    target.insert(target.end(), {{1, 0}, {-1, 0}});
    const Faces split{{0, 1, 4}, {1, 5, 4}, {2, 3, 5}, {3, 4, 5}};
    const DefectOverlay map(DefectMesh(points, faces), DefectMesh(target, split));
    // A line through the midpoints of two sides cuts off a quarter of the area.
    expect_weights(map.face(24), {{1, 0.75}, {3, 0.25}});
    expect_weights(map.face(25), {{1, 0.25}, {3, 0.75}});
}

TEST(DefectOverlay, ConstructorDistinguishesAnUnrepresentableOverlapFromZero)
{
    ATV_REQUIRE_EXTENDED_PRECISION();
    const Points outer{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    const DefectMesh target(outer, halves);
    Points points = outer;
    points.push_back({0, 0});
    const DefectOverlay aligned(DefectMesh(points, fan), target);
    expect_weights(aligned.face(2), {{1, 1.}});

    // Moving the fan center to (h,0) puts h/(2+h) of face 234 below
    // the diagonal. At the smallest positive h this rounds to zero.
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    points[4][0] = 2 * tiny;
    const DefectOverlay resolved(DefectMesh(points, fan), target);
    ASSERT_EQ(resolved.face(2).size(), 2U);
    EXPECT_EQ(resolved.face(2)[0].weight, tiny);
    points[4][0] = tiny;
    const DefectMesh source(points, fan);
    EXPECT_THROW((void)DefectOverlay(source, target), std::invalid_argument);
}

TEST(DefectOverlay, FacePreservesTinyPositiveAreas)
{
    constexpr double h = 0x1p-24;
    const Points corner{{0, 0}, {1, 0}, {0, 1}, {h, 0}, {0, h}};
    const Faces split{{0, 3, 4}, {3, 1, 2}, {3, 2, 4}};
    const DefectOverlay map(DefectMesh(triangle, single), DefectMesh(corner, split));
    const auto column = map.face(0);
    ASSERT_EQ(column.size(), 3U);
    // Similar right triangles with length ratio h.
    EXPECT_EQ(column[0].row, 0);
    EXPECT_NEAR(column[0].weight / (h * h), 1., 1e-10);
}

TEST(DefectOverlay, OwnerUsesStableNodeTriplesAtTranslatedCentroidTies)
{
    Points points = square;
    for (auto& p : points)
        p[0] += 0x1p50;
    const Faces reversed{{2, 3, 1}, {3, 0, 1}};
    const DefectOverlay map(DefectMesh(points, halves), DefectMesh(points, reversed));
    // Both centroids are on 13 and the sorted triple 013 precedes 123.
    EXPECT_EQ(map.owner(0), 1);
    EXPECT_EQ(map.owner(1), 1);
    EXPECT_THROW((void)map.owner(2), std::out_of_range);
}

TEST(DefectOverlay, OwnerDistinguishesBothSidesOfAMedian)
{
    const Faces split{{0, 1, 3}, {0, 3, 2}};
    for (const double delta : {-0x1p-42, -0x1p-52, 0., 0x1p-52, 0x1p-42})
    {
        Points points = triangle;
        points.push_back({0.5 + delta, 0.5 - delta});
        const DefectOverlay map(DefectMesh(triangle, single), DefectMesh(points, split));
        // det(point 3, centroid) = 2 delta / 3. Triple 013 wins a tie.
        EXPECT_EQ(map.owner(0), delta > 0 ? 1 : 0);
    }
}

TEST(DefectOverlay, OwnerDistinguishesQuadraticOffsetsFromTrueTies)
{
    const Points outer{{-2, -1}, {2, -1}, {0, 2}};
    const Faces split{{0, 1, 3}, {1, 4, 3}, {1, 2, 4}, {2, 0, 3}, {2, 3, 4}};
    for (const double d : {0., 0x1p-40})
    {
        Points points = outer;
        points.push_back({-0.5 - d, -0.5});
        points.push_back({0.5, 0.5 - d});
        const DefectOverlay map(DefectMesh(outer, single), DefectMesh(points, split));
        // The origin is the source centroid. Its signed doubled area
        // against 34 is d^2. Triple 134 wins only the exact tie.
        EXPECT_EQ(map.owner(0), d == 0 ? 1 : 4);
    }
}
} // namespace
