/// @file tests/cpu/multiscale/internal/test_traction_mesh.cpp
/// @brief Rigid planar coordinates and geometric validity of a P1 traction patch.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/traction_mesh.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::traction_mesh;
using Faces = std::vector<std::vector<int>>;
const std::vector<Vec3> square{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
const Faces triangles{{0, 1, 2}, {0, 2, 3}};
const std::array<Vec3, 1> site{{{0.75, 0.25, 0}}};

TEST(TractionMesh, TractionMeshReconstructsRowsAndSitesOfAnInclinedRectangleAtExtremeScales)
{
    // Orthogonal steps of length three give a 12 by 9 rectangle of diameter 15.
    const Vec3 origin{4, -2, 9};
    const Vec3 u{1, 2, 2};
    const Vec3 v{2, 1, -2};
    const Faces faces{{6, 3, 1}, {6, 3, 4}, {6, 5, 4}, {5, 1, 6}};
    for (const double scale : {1e-240, 1., 1e240})
    {
        SCOPED_TRACE(scale);
        const auto p = [&](double a, double b) { return (origin + u * a + v * b) * scale; };
        const std::array nodes{Vec3::zeros(), p(0, 0), Vec3::unit_z(), p(4, 0), p(4, 3), p(0, 3), p(2, 1.5)};
        // The last site is outside the rectangle. Coverage belongs to the surface trace.
        const std::array points{p(1, 1), p(4, 3), p(5, 1)};
        const auto mesh = traction_mesh(nodes, faces, points, 1.5 * scale);
        ASSERT_EQ(mesh.rows, (std::vector<int>{1, 3, 4, 5, 6}));
        ASSERT_EQ(mesh.faces, (Faces{{4, 1, 0}, {4, 1, 2}, {4, 3, 2}, {3, 0, 4}}));
        ASSERT_EQ(mesh.nodes.size(), mesh.rows.size());
        ASSERT_EQ(mesh.points.size(), points.size());
        EXPECT_NEAR(mesh.length, 0.1, 1e-15);
        const Vec3 x = (mesh.nodes[1] - mesh.nodes[0]) / 0.8;
        const Vec3 y = (mesh.nodes[3] - mesh.nodes[0]) / 0.6;
        const auto check = [&](const Vec3& flat, const Vec3& original) {
            EXPECT_EQ(flat.z(), 0);
            const Vec3 d = flat - mesh.nodes[0];
            const Vec3 recovered = p(5 * x.dot(d), 5 * y.dot(d));
            EXPECT_LT(((recovered - original) / scale).norm(), 3e-14);
        };
        for (std::size_t i = 0; i < mesh.rows.size(); ++i)
            check(mesh.nodes[i], nodes[mesh.rows[i]]);
        for (std::size_t i = 0; i < points.size(); ++i)
            check(mesh.points[i], points[i]);
    }
}

TEST(TractionMesh, TractionMeshPreservesVerticalConcavePatchThroughRowAndFacePermutations)
{
    std::vector<Vec3> nodes{{8, 0, 0}, {8, 1, 0}, {8, 2, 0}, {8, 2, 1}, {8, 1, 1}, {8, 1, 2}, {8, 0, 2}};
    Faces faces{{0, 1, 4}, {1, 2, 3}, {1, 3, 4}, {0, 4, 6}, {4, 5, 6}};
    const std::array points{Vec3{8, 1.5, 0.5}};
    std::ranges::reverse(nodes);
    std::ranges::reverse(faces);
    for (auto& face : faces)
    {
        for (int& n : face)
            n = 6 - n;
    }
    std::swap(faces[0][0], faces[0][2]);
    const auto mesh = traction_mesh(nodes, faces, points, 2);
    EXPECT_EQ(mesh.faces, faces);
    EXPECT_NEAR(mesh.length, 1 / std::sqrt(2.), 1e-15);
    ASSERT_EQ(mesh.nodes.size(), nodes.size());
    ASSERT_EQ(mesh.points.size(), 1U);
    for (std::size_t i = 0; i < nodes.size(); ++i)
        EXPECT_NEAR((mesh.nodes[i] - mesh.points[0]).norm() / mesh.length, (nodes[i] - points[0]).norm() / 2, 1e-14);
}

TEST(TractionMesh, TractionMeshKeepsOnlyTheSelectedTriangle)
{
    auto nodes = square;
    nodes[1].z() = 12;
    const std::array points{nodes[3]};
    const auto mesh = traction_mesh(nodes, Faces{{3, 0, 2}}, points, 1);
    EXPECT_EQ(mesh.rows, (std::vector<int>{0, 2, 3}));
    EXPECT_EQ(mesh.faces, (Faces{{2, 0, 1}}));
    ASSERT_EQ(mesh.nodes.size(), 3U);
    ASSERT_EQ(mesh.points.size(), 1U);
    EXPECT_EQ((mesh.points[0] - mesh.nodes[2]).norm(), 0);
}

TEST(TractionMesh, TractionMeshRejectsEmptyInputsAndMalformedFaceRows)
{
    EXPECT_THROW((void)traction_mesh({}, triangles, site, 1), std::invalid_argument);
    EXPECT_THROW((void)traction_mesh(square, {}, site, 1), std::invalid_argument);
    EXPECT_THROW((void)traction_mesh(square, triangles, {}, 1), std::invalid_argument);
    for (const auto& face : Faces{{}, {0, 1}, {0, 1, 2, 3}, {0, 1, -1}, {0, 1, 4}, {0, 1, 1}})
        EXPECT_THROW((void)traction_mesh(square, Faces{face}, site, 1), std::invalid_argument);
}

TEST(TractionMesh, TractionMeshRejectsInvalidRelativeLengths)
{
    for (double length : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((void)traction_mesh(square, triangles, site, length), std::invalid_argument);
    auto nodes = square;
    for (auto& p : nodes)
        p = p * 1e-200;
    EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1e200), std::invalid_argument);
    for (auto& p : nodes)
        p = p * 1e300;
    EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1e-250), std::invalid_argument);
}

TEST(TractionMesh, TractionMeshRejectsOffPlaneAndNonfiniteNodesAndSites)
{
    for (const double z : {1e-9, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        auto nodes = square;
        nodes[3].z() = z;
        EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1), std::invalid_argument);
        auto points = site;
        points[0].z() = z;
        EXPECT_THROW((void)traction_mesh(square, triangles, points, 1), std::invalid_argument);
    }
}

TEST(TractionMesh, TractionMeshRejectsLostSiteResolutionInASliverInsideThePatch)
{
    // A change of O(epsilon) in a flattened y coordinate changes the last
    // site's P1 weight by O(epsilon / height). Relabeling the square must
    // not make an unresolved triangle usable.
    for (int shift = 0; shift < 4; ++shift)
    {
        std::vector<Vec3> fan{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {.5, 1e-9, 0}};
        std::vector<std::vector<int>> cells;
        cells.reserve(4);
        for (int i = 0; i < 4; ++i)
            cells.push_back({(i + shift) % 4, (i + shift + 1) % 4, 4});
        std::rotate(fan.begin(), fan.begin() + (4 - shift) % 4, fan.begin() + 4);
        const std::array sample{Vec3{.5, 5e-10, 0}};
        EXPECT_THROW((void)traction_mesh(fan, cells, sample, 1e-6), std::invalid_argument);
        fan[4].y() = 1e-3;
        EXPECT_NO_THROW((void)traction_mesh(fan, cells, sample, 1e-6));
    }
}

TEST(TractionMesh, TractionMeshRejectsCollapsedAndIllResolvedTriangles)
{
    auto nodes = square;
    for (const double height : {0., 1e-11})
    {
        nodes[3] = {0.5, 0.5 + height, 0};
        EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1), std::invalid_argument);
    }
    nodes.assign(4, Vec3::zeros());
    EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1), std::invalid_argument);
    for (int i = 0; i < 4; ++i)
        nodes[i].x() = i;
    EXPECT_THROW((void)traction_mesh(nodes, triangles, site, 1), std::invalid_argument);
}

TEST(TractionMesh, TractionMeshRejectsRepeatedOverlappingAndNonmanifoldFaces)
{
    auto nodes = square;
    nodes.emplace_back(0.25, 0.125, 0);
    for (const auto& face : Faces{{0, 1, 2}, {2, 1, 0}, {0, 1, 4}, {2, 0, 4}})
    {
        EXPECT_THROW((void)traction_mesh(nodes, Faces{triangles[0], triangles[1], face}, site, 1),
                     std::invalid_argument);
    }
    // A repeated interior triangle would disappear if edge counts were taken modulo two.
    nodes.emplace_back(0.5, 0.125, 0);
    nodes.emplace_back(0.5, 0.25, 0);
    const Faces duplicate{{0, 1, 2}, {0, 2, 3}, {4, 5, 6}, {5, 4, 6}};
    EXPECT_THROW((void)traction_mesh(nodes, duplicate, site, 1), std::invalid_argument);
}

TEST(TractionMesh, TractionMeshRejectsSplitInteriorEdgesAndAliasedInteriorRows)
{
    auto nodes = square;
    nodes.emplace_back(0.5, 0.5, 0);
    nodes.emplace_back(0.5, 0.5, 0);
    const Faces split{{0, 1, 2}, {0, 4, 3}, {4, 2, 3}};
    const Faces aliased{{0, 1, 4}, {1, 2, 4}, {2, 3, 5}, {3, 0, 5}};
    EXPECT_THROW((void)traction_mesh(nodes, split, site, 1), std::invalid_argument);
    EXPECT_THROW((void)traction_mesh(nodes, aliased, site, 1), std::invalid_argument);
}

TEST(TractionMesh, TractionMeshRejectsBoundaryCrossingsAndTJunctionsAwayFromSites)
{
    // An edge-connected fan winds back into its first sector. No triangle
    // pair with a shared edge is folded and the only site is in the second sector.
    std::vector<Vec3> nodes{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}, {-2, 0, 0}, {0, -2, 0}, {}};
    const Faces fan{{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 5}};
    const std::array points{Vec3{-1, 0.25, 0}};
    for (const auto& last : {Vec3{1, 1, 0}, Vec3{1, 0, 0}, Vec3{2, 0, 0}, Vec3{3, 0, 0}})
    {
        nodes[5] = last;
        EXPECT_THROW((void)traction_mesh(nodes, fan, points, 1), std::invalid_argument);
    }
}

TEST(TractionMesh, TractionMeshRejectsAHoleDisconnectedPatchesAndVertexOnlyContact)
{
    const std::vector<Vec3> nodes{{0, 0, 0}, {3, 0, 0}, {3, 3, 0}, {0, 3, 0},
                                  {1, 1, 0}, {2, 1, 0}, {2, 2, 0}, {1, 2, 0}};
    const Faces ring{{0, 1, 5}, {0, 5, 4}, {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    EXPECT_THROW((void)traction_mesh(nodes, ring, site, 1), std::invalid_argument);
    EXPECT_THROW((void)traction_mesh(nodes, Faces{ring[0], ring[4]}, site, 1), std::invalid_argument);
    EXPECT_THROW((void)traction_mesh(nodes, Faces{ring[0], ring[2]}, site, 1), std::invalid_argument);
}
} // namespace
