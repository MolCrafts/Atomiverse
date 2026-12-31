/// @file tests/cpu/multiscale/internal/test_whitney_patch.cpp
/// @brief Exact costs and fields from triangle midpoint quadrature and constrained minimization.
#include "atomiverse/cpu/multiscale/internal/whitney_patch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace
{
using ATV::cpu::multiscale::internal::DefectMesh;
using ATV::cpu::multiscale::internal::PatchBoundary;
using ATV::cpu::multiscale::internal::whitney_patch;
using ATV::cpu::multiscale::internal::WhitneyPatch;
using Point = std::array<double, 2>;
using Face = std::array<int, 3>;
constexpr auto closed = PatchBoundary::Closed;
constexpr auto open = PatchBoundary::Open;
constexpr std::array square{Point{0, 0}, Point{1, 0}, Point{1, 1}, Point{0, 1}, Point{.5, .5}};
constexpr std::array fan{Face{0, 1, 4}, Face{1, 2, 4}, Face{2, 3, 4}, Face{3, 0, 4}};
constexpr std::array points{Point{0, 0}, Point{4, 0}, Point{4, 4}, Point{0, 4},
                            Point{1, 1}, Point{3, 1}, Point{3, 3}, Point{1, 3}};
constexpr std::array ring{Face{0, 1, 5}, Face{0, 5, 4}, Face{1, 2, 6}, Face{1, 6, 5}, Face{2, 3, 7},
                          Face{2, 7, 6}, Face{3, 0, 4}, Face{3, 4, 7}, Face{4, 5, 6}, Face{4, 6, 7}};

void check_cost(const WhitneyPatch& result, long double coefficient, int exponent = 0)
{
    if (exponent == 0)
    {
        EXPECT_EQ(result.cost_exponent, 0);
    }
    const auto expected = std::scalbn(coefficient, exponent - result.cost_exponent);
    ASSERT_TRUE(std::isfinite(expected));
    if (coefficient > 0)
    {
        ASSERT_GT(expected, 0);
    }
    EXPECT_LE(result.lower, expected);
    EXPECT_GE(result.upper, expected);
    EXPECT_LE(result.lower, result.cost);
    EXPECT_GE(result.upper, result.cost);
    EXPECT_LE(result.upper - result.lower, 1e-10L * expected);
    EXPECT_LE(std::abs(result.cost - expected), 1e-12L * expected);
}

TEST(WhitneyPatch, WhitneyPatchFreesEveryCutButKeepsPhysicalEdgesFixed)
{
    const DefectMesh mesh(square, fan);
    // For 04,14,24 the open family is (t,t+1/2,t). Its minimum is at
    // t=-1/4. Missing either cut would give the closed cost, above the disk cost.
    const std::array selected{1, 0};
    const std::array r{-.5, .5};
    const auto constrained = whitney_patch(mesh, selected, r, closed);
    check_cost(constrained, 1.L / 6);
    ASSERT_EQ(constrained.edges.size(), 1u);
    EXPECT_EQ(mesh.edges()[constrained.edges[0].edge], (std::array{1, 4}));
    EXPECT_EQ(constrained.edges[0].value, .5);
    const auto relaxed = whitney_patch(mesh, selected, r, open);
    check_cost(relaxed, 1.L / 24);
    ASSERT_EQ(relaxed.edges.size(), 3u);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(mesh.edges()[relaxed.edges[i].edge], (std::array{i, 4}));
        EXPECT_NEAR(relaxed.edges[i].value, i == 1 ? .25 : -.25, 1e-13);
    }
    for (auto mode : {closed, open})
    {
        const auto disk = whitney_patch(mesh, std::array{0, 1, 2, 3}, std::array{.5, -.5, 0., 0.}, mode);
        check_cost(disk, 5.L / 48);
        ASSERT_EQ(disk.edges.size(), 4u);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_EQ(mesh.edges()[disk.edges[i].edge], (std::array{i, 4}));
            EXPECT_NEAR(disk.edges[i].value, i == 1 ? .375 : -.125, 1e-13);
        }
    }
}

TEST(WhitneyPatch, WhitneyPatchRetainsTheCycleAroundAnUnselectedHole)
{
    const DefectMesh mesh(points, ring);
    const std::array selected{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array r{1., -1., 0., 0., 0., 0., 0., 0.};
    // No interior vertex has a complete fan here. The eight-edge cycle
    // still permits a common shift t, with cost 5/8 - 2t + 12t².
    const auto result = whitney_patch(mesh, selected, r, closed);
    check_cost(result, 13.L / 24);
    ASSERT_EQ(result.edges.size(), 8u);
    int previous = -1;
    for (const auto& [edge, value] : result.edges)
    {
        EXPECT_GT(edge, previous);
        previous = edge;
        const auto endpoints = mesh.edges()[edge];
        EXPECT_LT(endpoints[0], 4);
        EXPECT_GE(endpoints[1], 4);
        EXPECT_NEAR(value, (endpoints == std::array{0, 5} ? -11. : 1.) / 12, 1e-13);
    }
    check_cost(whitney_patch(mesh, selected, r, open), 127.L / 280);
}

TEST(WhitneyPatch, WhitneyPatchChecksEachComponentWithoutJoiningAtAVertex)
{
    const DefectMesh mesh(square, fan);
    const std::array opposite{0, 2};
    const std::array r{1., -1.};
    EXPECT_THROW((void)whitney_patch(mesh, opposite, r, closed), std::invalid_argument);
    check_cost(whitney_patch(mesh, opposite, r, open), 1.L / 6);
    const auto zero = whitney_patch(mesh, opposite, std::array{0., 0.}, closed);
    check_cost(zero, 0);
    EXPECT_TRUE(zero.edges.empty());
    const DefectMesh annulus(points, ring);
    const std::array separate{0, 1, 4, 5};
    const std::array balanced{1., -1., 2., -2.};
    check_cost(whitney_patch(annulus, separate, balanced, closed), 25.L / 8);
    check_cost(whitney_patch(annulus, separate, balanced, open), 575.L / 504);
    const std::array bad{1., 0., -1., 0.};
    EXPECT_THROW((void)whitney_patch(annulus, separate, bad, closed), std::invalid_argument);
    check_cost(whitney_patch(annulus, separate, bad, open), 31.L / 108);
}

TEST(WhitneyPatch, WhitneyPatchResolvesDisjointLoadsIndependently)
{
    auto skew = points;
    skew[6] = {13. / 4, 23. / 8};
    const DefectMesh mesh(skew, ring);
    constexpr double tiny = 0x1p-600;
    const auto result = whitney_patch(mesh, std::array{0, 1, 4, 5}, std::array{1., -1., tiny, -tiny}, open);
    ASSERT_EQ(result.edges.size(), 8u);
    // The second component has a different metric, so it needs a separate
    // convergence check even though its energy is negligible in the sum.
    double x27 = 0;
    for (const auto& [edge, value] : result.edges)
    {
        if (mesh.edges()[edge] == std::array{2, 7})
            x27 = value;
    }
    EXPECT_NEAR(x27 / tiny, -581. / 1023, 1e-13);
}

TEST(WhitneyPatch, WhitneyPatchPreservesSignAndScaleWhenSquaredCostsUnderflowBinary64)
{
    const DefectMesh mesh(square, fan);
    constexpr double tiny = 0x1p-597;
    const auto result = whitney_patch(mesh, std::array{0, 1}, std::array{-tiny, tiny}, open);
    check_cost(result, 1.L / 6, -1194);
    ASSERT_EQ(result.edges.size(), 3u);
    EXPECT_NEAR(result.edges[0].value / tiny, .5, 1e-13);
    EXPECT_NEAR(result.edges[1].value / tiny, -.5, 1e-13);
    EXPECT_NEAR(result.edges[2].value / tiny, .5, 1e-13);
}

TEST(WhitneyPatch, WhitneyPatchAlignsSquaredCostsAcrossIndependentComponents)
{
    const DefectMesh mesh(square, fan);
    // Each isolated open face carries half its circulation on each
    // free spoke. Its squared norm is one twelfth of the load squared.
    for (const int power : {-600, 600})
    {
        const double a = std::scalbn(1., power);
        for (const auto loads : {std::array{a, -2 * a}, std::array{-2 * a, a}})
        {
            const auto result = whitney_patch(mesh, std::array{0, 2}, loads, open);
            check_cost(result, 5.L / 12, 2 * power);
            ASSERT_EQ(result.edges.size(), 4U);
            for (const auto& [edge, value] : result.edges)
            {
                const auto face = mesh.edges()[edge][0] < 2 ? 0 : 1;
                EXPECT_NEAR(std::abs(value / loads[face]), .5, 1e-13);
            }
        }
    }
}

TEST(WhitneyPatch, WhitneyPatchBalancesLargeOpposingLoadsInAnyOrder)
{
    const DefectMesh mesh(square, fan);
    constexpr double a = 0x1p1023;
    std::array order{0, 1, 2, 3};
    do
    {
        std::array<double, 4> loads{};
        for (std::size_t i = 0; i < order.size(); ++i)
            loads[i] = order[i] % 2 ? -a : a;
        const auto result = whitney_patch(mesh, order, loads, closed);
        check_cost(result, 1.L / 3, 2046);
        ASSERT_EQ(result.edges.size(), 4U);
        for (const auto& [edge, value] : result.edges)
        {
            const auto [u, v] = mesh.edges()[edge];
            EXPECT_EQ(v, 4);
            EXPECT_EQ(value, u % 2 ? a / 2 : -a / 2);
        }
    } while (std::ranges::next_permutation(order).found);

    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    EXPECT_THROW((void)whitney_patch(mesh, order, std::array{a, -a, tiny, -2 * tiny}, closed), std::invalid_argument);
}

TEST(WhitneyPatch, WhitneyPatchAllowsOnlyTheRoundedPairedOwner)
{
    const DefectMesh mesh(square, fan);
    const std::array selected{0, 1, 2};
    const double owner = .1 + .2;
    EXPECT_NO_THROW((void)whitney_patch(mesh, selected, std::array{owner, -.1, -.2}, closed));
    // The owner and largest non-owner can tie after rounding. Row order
    // must not determine whether the tiny third contribution is accepted.
    constexpr double sliver = 0x1p-70;
    const auto reordered = whitney_patch(mesh, std::array{1, 0, 2}, std::array{-1., 1., -sliver}, closed);
    ASSERT_EQ(reordered.edges.size(), 2u);
    EXPECT_EQ(reordered.edges[1].value, sliver);
    const std::array wrong{std::nextafter(owner, 0.), -.1, -.2};
    EXPECT_THROW((void)whitney_patch(mesh, selected, wrong, closed), std::invalid_argument);
    const std::array unequal{1., -std::nextafter(1., 0.)};
    EXPECT_THROW((void)whitney_patch(mesh, std::array{0, 1}, unequal, closed), std::invalid_argument);
}

TEST(WhitneyPatch, WhitneyPatchRejectsUnrepresentableFieldsAndUnresolvedMetrics)
{
    const DefectMesh mesh(square, fan);
    constexpr double smallest = std::numeric_limits<double>::denorm_min();
    EXPECT_THROW((void)whitney_patch(mesh, std::array{0, 1}, std::array{smallest, -smallest}, open),
                 std::invalid_argument);
    constexpr std::array thin{Point{0, 0}, Point{1, 0}, Point{1, 1e-8}, Point{0, 1e-8}};
    const DefectMesh strip(thin, std::array{Face{0, 1, 2}, Face{0, 2, 3}});
    EXPECT_THROW((void)whitney_patch(strip, std::array{0, 1}, std::array{1., -1.}, closed), std::invalid_argument);
}

TEST(WhitneyPatch, WhitneyPatchRejectsMissingInvalidOrIncompatibleRows)
{
    const DefectMesh mesh(square, fan);
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    for (auto mode : {closed, open})
    {
        EXPECT_THROW((void)whitney_patch(mesh, {}, {}, mode), std::invalid_argument);
        EXPECT_THROW((void)whitney_patch(mesh, std::array{0}, {}, mode), std::invalid_argument);
        EXPECT_THROW((void)whitney_patch(mesh, std::array{0}, std::array{nan}, mode), std::invalid_argument);
        for (auto bad : {std::array{0, 0}, std::array{0, 4}, std::array{-1, 1}})
            EXPECT_THROW((void)whitney_patch(mesh, bad, std::array{0., 0.}, mode), std::invalid_argument);
        const DefectMesh single{std::span(square).first(3), std::array<Face, 1>{Face{0, 1, 2}}};
        EXPECT_THROW((void)whitney_patch(single, std::array{0}, std::array{1.}, mode), std::invalid_argument);
        EXPECT_THROW((void)whitney_patch(single, std::array{0}, std::array{0x1p-600}, mode), std::invalid_argument);
    }
}
} // namespace
