#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/linear_solver.h"

using ATV::cpu::fem::SparseCholesky;
using ATV::cpu::fem::SparseMatrix;
using ATV::cpu::linalg::RealVector;

TEST(SparseCholesky, SolvePermutedGreenColumnAtDifferentScales)
{
    // Unit segments, fixed endpoints 0 and 8. A unit load at 3 gives
    // G(i,3) = min(i,3) (8 - max(i,3)) / 8 by continuity and a unit slope drop.
    constexpr std::array<int, 7> order{3, 6, 2, 5, 1, 4, 0};
    constexpr std::array<double, 7> exact{0.625, 1.25, 1.875, 1.5, 1.125, 0.75, 0.375};
    for (const double scale : {1e-150, 1.0, 1e150})
    {
        std::vector<std::map<int, double>> rows(order.size());
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            rows[order[i]][order[i]] = 2 * scale;
            if (i > 0)
                rows[order[i]][order[i - 1]] = rows[order[i - 1]][order[i]] = -scale;
        }
        RealVector load = xt::zeros<double>({order.size()});
        load(order[2]) = scale;
        const auto u = SparseCholesky{}.solve(SparseMatrix(rows), load);
        for (std::size_t i = 0; i < order.size(); ++i)
            EXPECT_NEAR(u(order[i]), exact[i], 1e-13);
    }
}

TEST(SparseCholesky, SolveWithFillAcrossACycle)
{
    // Four unit springs in a ring, each node also tethered to ground.
    // A unit load on every node translates the ring by one.
    const SparseMatrix ring({{{0, 3}, {1, -1}, {3, -1}},
                             {{0, -1}, {1, 3}, {2, -1}},
                             {{1, -1}, {2, 3}, {3, -1}},
                             {{0, -1}, {2, -1}, {3, 3}}});
    const auto u = SparseCholesky{}.solve(ring, RealVector{1, 1, 1, 1});
    for (const double value : u)
        EXPECT_NEAR(value, 1.0, 1e-14);
}

TEST(SparseCholesky, SolveGroundedStarWithPointLoad)
{
    // Each spoke and the hub's tether to ground have unit stiffness.
    // Only the loaded spoke and the tether stretch, each by one.
    constexpr int n = 1024;
    for (const int hub : {0, n / 2})
    {
        std::vector<std::map<int, double>> rows(n);
        rows[hub][hub] = n;
        for (int i = 0; i < n; ++i)
        {
            if (i == hub)
                continue;
            rows[i][i] = 1;
            rows[i][hub] = rows[hub][i] = -1;
        }
        RealVector load = xt::zeros<double>({n});
        load(n - 1) = 1;
        const auto u = SparseCholesky{}.solve(SparseMatrix(rows), load);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(u(i), i == n - 1 ? 2.0 : 1.0, 1e-14);
    }
}

TEST(SparseCholesky, SolveEmptyWhenAllValuesHeld)
{
    const auto u = SparseCholesky{}.solve(SparseMatrix({}), xt::zeros<double>({0}));
    EXPECT_EQ(u.size(), 0U);
}

TEST(SparseCholesky, SolveRejectsRigidModeEvenForCompatibleLoads)
{
    const SparseMatrix free_bar({{{0, 1}, {1, -1}}, {{0, -1}, {1, 1}}});
    EXPECT_THROW((void)SparseCholesky{}.solve(free_bar, RealVector{1, -1}), std::runtime_error);
    EXPECT_THROW((void)SparseCholesky{}.solve(free_bar, RealVector{0, 0}), std::runtime_error);
}

TEST(SparseCholesky, SolveRejectsFloatingBarWithUnequalLengths)
{
    // EA = 1, lengths 1 and 300. Elimination leaves the middle pivot
    // (1 + 1/300) - 1, whose cancellation affects the final pivot.
    constexpr double k = 1.0 / 300;
    const SparseMatrix floating({{{0, 1}, {1, -1}}, {{0, -1}, {1, 1 + k}, {2, -k}}, {{1, -k}, {2, k}}});
    EXPECT_THROW((void)SparseCholesky{}.solve(floating, RealVector{0, 0, 0}), std::runtime_error);
}

TEST(SparseCholesky, SolveSupportedBarWithUnequalLengths)
{
    // EA = 1. Hold the last node. A unit force at the first stretches each segment by its length.
    constexpr double k = 1.0 / 300;
    const SparseMatrix supported({{{0, 1}, {1, -1}}, {{0, -1}, {1, 1 + k}}});
    const auto u = SparseCholesky{}.solve(supported, RealVector{1, 0});
    EXPECT_NEAR(u(0), 301.0, 1e-10);
    EXPECT_NEAR(u(1), 300.0, 1e-10);
}

TEST(SparseCholesky, SolveRejectsPivotWithinRoundoff)
{
    // The last Schur complement is positive but only one ulp at unit scale.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const SparseMatrix nearly_free({{{0, 1}, {1, -1}}, {{0, -1}, {1, 1 + eps}}});
    EXPECT_THROW((void)SparseCholesky{}.solve(nearly_free, RealVector{0, 0}), std::runtime_error);
}

TEST(SparseCholesky, SolveRejectsIndefiniteDespitePositiveDiagonal)
{
    const SparseMatrix indefinite({{{0, 1}, {1, 2}}, {{0, 2}, {1, 1}}});
    EXPECT_THROW((void)SparseCholesky{}.solve(indefinite, RealVector{1, 1}), std::runtime_error);
}

TEST(SparseCholesky, SolveRejectsInvalidData)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    using Rows = std::vector<std::map<int, double>>;
    const SparseMatrix unit(Rows{{{0, 1.0}}});
    EXPECT_THROW((void)SparseCholesky{}.solve(unit, RealVector{1, 2}), std::invalid_argument);
    EXPECT_THROW((void)SparseCholesky{}.solve(unit, RealVector{inf}), std::invalid_argument);
    EXPECT_THROW((void)SparseCholesky{}.solve(SparseMatrix(Rows{{{1, 1.0}}}), RealVector{1}), std::invalid_argument);
    EXPECT_THROW((void)SparseCholesky{}.solve(SparseMatrix(Rows{{{0, inf}}}), RealVector{1}), std::invalid_argument);
}
