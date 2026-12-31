/// @file tests/cpu/multiscale/internal/test_moving_crossings.cpp
/// @brief Exact crossing times and topology on linearly deforming surface patches.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/moving_crossings.h"

namespace
{
using ATV::Vec3;
using ATV::cpu::multiscale::internal::moving_crossings;
using ATV::cpu::multiscale::internal::MovingFrame;
using Faces = std::vector<std::vector<int>>;

struct Site
{
    Vec3 point;
    std::vector<Vec3> nodes;
    Vec3 force = Vec3::zeros();
    double rate = 0;
    std::vector<double> temperatures = std::vector<double>(nodes.size());

    [[nodiscard]] MovingFrame view() const { return {{&point, 1}, {&force, 1}, {&rate, 1}, nodes, temperatures}; }
};

Site shear(double s, double intercept = 3.0 / 32)
{
    return {{0.75 - s / 2, intercept + s / 4, 2},
            {{0, 0, 0}, {1, s, 0}, {1, s - 1, 1 + s}, {0, -1, 0}, {0, 1, 0}},
            {1 - 4 * s, 0, 0}};
}

const Faces mixed{{0, 1, 4}, {0, 1, 2, 3}};
const Faces grid{{0, 1, 4, 3}, {1, 2, 5, 4}, {3, 4, 7, 6}, {4, 5, 8, 7}};

Site square(double x, double y)
{
    return {{x, y, 1},
            {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {1, 1, 0}, {2, 1, 0}, {0, 2, 0}, {1, 2, 0}, {2, 2, 0}}};
}

TEST(MovingCrossings, MovingCrossingsResolvesTwoChangesAtOneMovingEdge)
{
    // y - sx = (s - 1/4)(s - 3/4)/2. The force 1 - 4s vanishes only at the first root.
    for (bool reverse : {false, true})
    {
        const auto a = shear(reverse ? 1 : 0);
        const auto b = shear(reverse ? 0 : 1);
        for (const auto& faces : {mixed, Faces{{4, 1, 0}, {2, 3, 0, 1}}})
        {
            const auto parts = moving_crossings(faces, a.view(), b.view());
            ASSERT_EQ(parts.size(), 3U);
            constexpr std::array times{0., 0.25, 0.75, 1.};
            for (std::size_t j = 0; j < parts.size(); ++j)
            {
                EXPECT_EQ(parts[j].atom, 0U);
                EXPECT_EQ(parts[j].owner, j % 2);
                EXPECT_EQ(parts[j].s0, times[j]);
                EXPECT_EQ(parts[j].s1, times[j + 1]);
                EXPECT_EQ(parts[j].loaded, j == (reverse ? 1U : 2U));
            }
        }
    }
}

TEST(MovingCrossings, MovingCrossingsDistinguishesIrrationalRootsAndTangencies)
{
    // For intercept 1/16 solve s^2 - s + 1/8 = 0.
    const auto parts = moving_crossings(mixed, shear(0, 0.0625).view(), shear(1, 0.0625).view());
    ASSERT_EQ(parts.size(), 3U);
    EXPECT_NEAR(parts[0].s1, (1 - std::sqrt(0.5)) / 2, 1e-15);
    EXPECT_NEAR(parts[1].s1, (1 + std::sqrt(0.5)) / 2, 1e-15);
    EXPECT_TRUE(parts[1].loaded);
    EXPECT_TRUE(parts[2].loaded);

    // A repeated root at 1/2 touches the edge without entering the quadrilateral.
    const auto touch = moving_crossings(mixed, shear(0, 0.125).view(), shear(1, 0.125).view());
    ASSERT_EQ(touch.size(), 1U);
    EXPECT_EQ(touch.front().owner, 0U);
    EXPECT_EQ(touch.front().s1, 1);
    const auto close = moving_crossings(mixed, shear(0, std::nextafter(0.125, 0.)).view(), shear(1, 0.125).view());
    ASSERT_EQ(close.size(), 3U);
    EXPECT_LT(close[0].s1, 0.5);
    EXPECT_GT(close[1].s1, 0.5);
}

TEST(MovingCrossings, MovingCrossingsResolvesExactLoadsAtNonrepresentableTimes)
{
    auto a = square(0.5, 0.25);
    auto b = square(2, 0.25);
    // The x crossing is at 1/3, where -1 + 3s is zero.
    a.force = {0, 0, -1};
    b.force = {0, 0, 2};
    auto parts = moving_crossings(grid, a.view(), b.view());
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_EQ(parts[1].s0, 1. / 3);
    EXPECT_FALSE(parts[1].loaded);
    b.force.z() = std::nextafter(2., 1.);
    parts = moving_crossings(grid, a.view(), b.view());
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_TRUE(parts[1].loaded);

    // At 1/2 both rounding to zero and overflow in the force difference
    // would hide the distinction between exact cancellation and a nonzero load.
    b.point.x() = 1.5;
    a.force.z() = std::numeric_limits<double>::max();
    b.force.z() = -a.force.z();
    parts = moving_crossings(grid, a.view(), b.view());
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_FALSE(parts[1].loaded);
    a.force.x() = std::numeric_limits<double>::denorm_min();
    parts = moving_crossings(grid, a.view(), b.view());
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_TRUE(parts[1].loaded);
}

TEST(MovingCrossings, MovingCrossingsKeepsShortIntervalsAndRejectsUnresolvedOnes)
{
    // x = 1/2 + s and y = x - d cross two neighbouring grid edges d apart.
    const auto diagonal = [](double d) {
        return moving_crossings(grid, square(0.5, 0.5 - d).view(), square(1.5, 1.5 - d).view());
    };
    const auto parts = diagonal(0x1p-46);
    ASSERT_EQ(parts.size(), 3U);
    EXPECT_EQ(parts[0].owner, 0U);
    EXPECT_EQ(parts[1].owner, 1U);
    EXPECT_EQ(parts[2].owner, 3U);
    EXPECT_EQ(parts[1].s0, 0.5);
    EXPECT_EQ(parts[1].s1, 0.5 + 0x1p-46);
    EXPECT_THROW(diagonal(0x1p-54), std::invalid_argument);
    EXPECT_THROW(diagonal(0), std::invalid_argument); // Vertex-only jump.

    auto a = square(-0.5, 0.5);
    auto b = square(1e-20, 0.5);
    for (auto* frame : {&a, &b})
    {
        for (auto& node : frame->nodes)
            node.x() -= 1;
    }
    EXPECT_THROW((void)moving_crossings(grid, a.view(), b.view()), std::invalid_argument);
    a.point.x() = -0x1p-125;
    b.point.x() = 0.5;
    EXPECT_THROW((void)moving_crossings(grid, a.view(), b.view()), std::invalid_argument);
}

TEST(MovingCrossings, MovingCrossingsChecksAdjacencyAtStepBoundaries)
{
    constexpr std::array<std::size_t, 1> prior{0};
    const auto step = moving_crossings(mixed, shear(0.25).view(), shear(0.75).view(), prior);
    ASSERT_EQ(step.size(), 1U);
    EXPECT_EQ(step[0].owner, 1U);
    EXPECT_FALSE(step[0].loaded);

    const auto corner = square(1, 1);
    const auto end = square(1.5, 1.5);
    EXPECT_THROW((void)moving_crossings(grid, corner.view(), end.view(), prior), std::invalid_argument);
    constexpr std::array<std::size_t, 1> outside{4};
    EXPECT_THROW((void)moving_crossings(grid, corner.view(), end.view(), outside), std::invalid_argument);
    constexpr std::array<std::size_t, 2> extra{0, 1};
    EXPECT_THROW((void)moving_crossings(grid, corner.view(), end.view(), extra), std::invalid_argument);

    // A path along a common edge has identical interpolation from either side.
    const auto edge = moving_crossings(grid, square(1, 0.25).view(), square(1, 0.75).view());
    ASSERT_EQ(edge.size(), 1U);
    EXPECT_EQ(edge[0].owner, 0U);
}

TEST(MovingCrossings, MovingCrossingsRejectsNonuniqueProjectionEvenAtOneInstant)
{
    auto a = shear(0, 0.125);
    auto b = shear(1, 0.125);
    for (auto* frame : {&a, &b})
    {
        frame->nodes.push_back(frame->nodes[0]);
        frame->nodes.push_back(frame->nodes[1]);
        frame->temperatures.resize(frame->nodes.size());
    }
    // At the sole tangent instant the two local coordinates coincide
    // geometrically but represent different node pairs.
    const Faces disconnected{{0, 1, 4}, {5, 6, 2, 3}};
    EXPECT_THROW((void)moving_crossings(disconnected, a.view(), b.view()), std::invalid_argument);
    const Faces overlap{{0, 1, 4}, {5, 6, 4}};
    EXPECT_THROW((void)moving_crossings(overlap, a.view(), b.view()), std::invalid_argument);
}

TEST(MovingCrossings, MovingCrossingsRejectsIllConditionedOrInvalidMeshes)
{
    const Faces triangle{{0, 1, 2}};
    Site a{{0.25, 0.25, 0}, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    auto b = a;
    // All projected edges vanish at s = 1/4, although both endpoints are convex.
    for (auto& node : b.nodes)
        node = node * (-3);
    b.point = b.point * (-3);
    EXPECT_THROW((void)moving_crossings(triangle, a.view(), b.view()), std::invalid_argument);
    a.point = {0, 0, 0};
    a.nodes[2].y() = 1e-10;
    EXPECT_THROW((void)moving_crossings(triangle, a.view(), a.view()), std::invalid_argument);
    a.nodes[2].y() = std::nextafter(1e-10, 1.);
    EXPECT_EQ(moving_crossings(triangle, a.view(), a.view()).size(), 1U);
    const auto r = shear(0);
    const auto s = shear(1);
    for (const Faces& invalid :
         {Faces{}, Faces{{0, 1}}, Faces{{0, 1, -1}}, Faces{{0, 1, 5}}, Faces{{0, 1, 0}}, Faces{{0, 1, 4}, {4, 1, 0}},
          Faces{{0, 1, 4}, {0, 1, 2, 3}, {0, 1, 3}}, Faces{{0, 2, 1, 3}}})
        EXPECT_THROW((void)moving_crossings(invalid, r.view(), s.view()), std::invalid_argument);
    // An exactly positive coordinate beyond the hypotenuse cannot be absorbed by a tolerance.
    a.nodes[2].y() = 1;
    a.point = {1, 1e-20, 0};
    EXPECT_THROW((void)moving_crossings(triangle, a.view(), a.view()), std::invalid_argument);
}

TEST(MovingCrossings, MovingCrossingsRejectsMismatchedOrNonfiniteFields)
{
    const auto a = shear(0);
    auto b = shear(1);
    const auto reject = [&](const MovingFrame& v) {
        EXPECT_THROW((void)moving_crossings(mixed, a.view(), v), std::invalid_argument);
    };
    auto view = b.view();
    view.positions = {};
    reject(view);
    view = b.view();
    view.forces = {};
    reject(view);
    view = b.view();
    view.heat_rates = {};
    reject(view);
    view = b.view();
    view.nodes = {};
    reject(view);
    view = b.view();
    view.temperatures = {};
    reject(view);
    for (auto* value : {&b.point.x(), &b.nodes.back().z(), &b.force.y(), &b.rate, &b.temperatures.back()})
    {
        const auto saved = *value;
        *value = std::numeric_limits<double>::quiet_NaN();
        reject(b.view());
        *value = saved;
    }
    b.point.z() = 10001;
    reject(b.view());
}
} // namespace
