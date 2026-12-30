/// @file tests/cpu/finite_element/test_brick_mesh.cpp
/// @brief Tensor-product geometry and topology of structured bricks.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/brick_mesh.h"

using namespace ATV::cpu::fem;

namespace
{
using Point = std::array<double, 3>;
constexpr Point kLower{1, 2, 3};
constexpr Point kUpper{5, 11, 19};

// Unit cube in local order, then midpoints of its twelve edges.
constexpr std::array<Point, 20> kReference{{{0, 0, 0},   {1, 0, 0},   {1, 1, 0},   {0, 1, 0},   {0, 0, 1},
                                            {1, 0, 1},   {1, 1, 1},   {0, 1, 1},   {0.5, 0, 0}, {1, 0.5, 0},
                                            {0.5, 1, 0}, {0, 0.5, 0}, {0.5, 0, 1}, {1, 0.5, 1}, {0.5, 1, 1},
                                            {0, 0.5, 1}, {0, 0, 0.5}, {1, 0, 0.5}, {1, 1, 0.5}, {0, 1, 0.5}}};

void check_bricks(const Element& element, std::array<int, 3> counts, Point upper, int expected_nodes)
{
    ATV::cpu::Frame frame(2);
    frame.blocks.try_emplace("other", 7);
    add_brick_mesh(frame, element, counts, kLower, upper);
    EXPECT_EQ(frame.nlocal(), 2);
    EXPECT_EQ(frame.block("other").rows(), 7);
    ASSERT_EQ(frame.block("nodes").rows(), expected_nodes);
    const int cells = counts[0] * counts[1] * counts[2];
    ASSERT_EQ(frame.block("elements").rows(), cells);
    const auto ids = frame.span(kElementNodes);
    ASSERT_EQ(ids.cols(), element.order() == 1 ? 8 : 20);

    std::vector<ATV::Vec3> xyz(expected_nodes);
    for (int d = 0; d < 3; ++d)
    {
        const auto position = frame.span(kNodePosition[d]);
        for (int r = 0; r < expected_nodes; ++r)
            xyz[r][d] = position[r];
    }
    std::map<Point, int> shared;
    std::set<Point> origins;
    std::array<std::map<std::set<int>, int>, 3> faces;
    double volume = 0;
    for (int e = 0; e < cells; ++e)
    {
        for (int n = 0; n < ids.cols(); ++n)
        {
            ASSERT_GE(ids(e, n), 0);
            ASSERT_LT(ids(e, n), expected_nodes);
        }
        const auto& origin = xyz[ids(e, 0)];
        EXPECT_TRUE(origins.insert({origin.x(), origin.y(), origin.z()}).second);
        for (int n = 0; n < ids.cols(); ++n)
        {
            Point point{};
            for (int d = 0; d < 3; ++d)
            {
                const double h = d + 2;
                EXPECT_EQ(std::fmod(origin[d] - kLower[d], h), 0);
                point[d] = origin[d] + h * kReference[n][d];
                EXPECT_GE(point[d], kLower[d]);
                EXPECT_LE(point[d], upper[d]);
                EXPECT_DOUBLE_EQ(xyz[ids(e, n)][d], point[d]);
            }
            // All cells incident on a geometric point must name the same row.
            EXPECT_EQ(shared.try_emplace(point, ids(e, n)).first->second, ids(e, n));
        }
        const auto dx = xyz[ids(e, 1)] - origin;
        const auto dy = xyz[ids(e, 3)] - origin;
        const auto dz = xyz[ids(e, 4)] - origin;
        const double determinant = dx.dot(dy.cross(dz));
        EXPECT_DOUBLE_EQ(determinant, 24);
        volume += determinant;
        for (int f = 0; f < 6; ++f)
        {
            std::set<int> face;
            for (const auto& node : element.faces()[f])
                face.insert(ids(e, node.node));
            EXPECT_EQ(face.size(), static_cast<std::size_t>(4 * element.order()));
            ++faces[f / 2][face];
        }
    }
    EXPECT_EQ(shared.size(), xyz.size());
    EXPECT_DOUBLE_EQ(volume, 24.0 * cells);
    for (int d = 0; d < 3; ++d)
    {
        int boundary = 0;
        int interior = 0;
        for (const auto& [face, count] : faces[d])
        {
            ASSERT_TRUE(count == 1 || count == 2);
            if (count == 1)
            {
                ++boundary;
            }
            else
            {
                ++interior;
            }
        }
        // Two exterior planes and n_d - 1 interior planes. For 2x3x4:
        // (24,16,12) boundary and (12,16,18) shared faces.
        EXPECT_EQ(boundary, 2 * cells / counts[d]);
        EXPECT_EQ(interior, cells - cells / counts[d]);
    }
}
} // namespace

TEST(BrickMesh, AddBrickMeshSharesCornersAndEdgeMidpoints)
{
    // 24 cells, 60 vertices and 40 + 45 + 48 edge midpoints. Permuting
    // counts changes the longest axis while preserving these totals.
    std::array counts{2, 3, 4};
    do
    {
        Point upper = kLower;
        for (int d = 0; d < 3; ++d)
            upper[d] += counts[d] * (d + 2);
        check_bricks(LinearHexahedron(), counts, upper, 60);
        check_bricks(QuadraticHexahedron(), counts, upper, 193);
    } while (std::ranges::next_permutation(counts).found);
}

TEST(BrickMesh, AddBrickMeshBisectsStoredEdgesOnRefinedBricks)
{
    // On a 3 m span with 300 cells, independently interpolating y at
    // 201.5 / 300 misses the midpoint of the stored endpoints by one ulp.
    ATV::cpu::Frame mesh;
    add_brick_mesh(mesh, QuadraticHexahedron(), {1, 300, 1}, {0, 0, 0}, {0.01, 3, 0.01});
    const auto ids = mesh.span(kElementNodes);
    const auto y = mesh.span(kNodePosition[1]);
    for (int e = 0; e < 300; ++e)
        EXPECT_EQ(y[ids(e, 9)], (y[ids(e, 1)] + y[ids(e, 2)]) / 2);
}

TEST(BrickMesh, AddBrickMeshSupportsOneCellAndEnhancedStrain)
{
    check_bricks(LinearHexahedron(HexahedronStrain::Enhanced), {1, 1, 1}, {3, 5, 7}, 8);
    check_bricks(QuadraticHexahedron(), {1, 1, 1}, {3, 5, 7}, 20);
}

TEST(BrickMesh, AddBrickMeshRejectsInvalidGeometryBeforeMutation)
{
    ATV::cpu::Frame frame;
    const QuadraticHexahedron brick;
    const auto add = [&](std::array<int, 3> counts, Point upper) {
        add_brick_mesh(frame, brick, counts, kLower, upper);
    };
    EXPECT_THROW(add_brick_mesh(frame, LinearTetrahedron(), {1, 1, 1}, kLower, kUpper), std::invalid_argument);
    EXPECT_THROW(add({0, 1, 1}, kUpper), std::invalid_argument);
    EXPECT_THROW(add({1, 1, -1}, kUpper), std::invalid_argument);
    EXPECT_THROW(add({1, 1, 1}, {5, 2, 19}), std::invalid_argument);
    EXPECT_THROW(add({1, 1, 1}, {5, 11, 2}), std::invalid_argument);
    EXPECT_THROW(add({1, 1, 1}, {5, 11, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW(add({1, 1, 1}, {5, std::numeric_limits<double>::quiet_NaN(), 19}), std::invalid_argument);
    EXPECT_THROW(add({1, 1, 1}, {std::nextafter(1.0, 2.0), 11, 19}), std::invalid_argument);
    EXPECT_THROW(add({1, 1, std::numeric_limits<int>::max()}, kUpper), std::overflow_error);
    EXPECT_THROW(add({1000, 1000, 1000}, kUpper), std::overflow_error);
    EXPECT_FALSE(frame.blocks.contains("nodes"));
    EXPECT_FALSE(frame.blocks.contains("elements"));
}

TEST(BrickMesh, AddBrickMeshRejectsEitherOccupiedBlock)
{
    for (const auto* key : {"nodes", "elements"})
    {
        ATV::cpu::Frame frame;
        frame.blocks.try_emplace(key, 7);
        const auto before = frame.blocks.size();
        EXPECT_THROW(add_brick_mesh(frame, LinearHexahedron(), {1, 1, 1}, kLower, kUpper), std::invalid_argument);
        EXPECT_EQ(frame.blocks.size(), before);
        EXPECT_EQ(frame.block(key).rows(), 7);
    }
}
