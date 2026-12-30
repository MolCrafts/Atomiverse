#pragma once
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "polymer_move_helpers.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <vector>

namespace atv_test::montecarlo
{
using namespace ATV;
inline Vec3 polymer_point(cpu::Frame& frame, int i)
{
    return {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]};
}

/// Seeds `rng` so that a closure move with the returned maximum angle draws
/// `angle`, and then draws root `target` of `roots` (0: the move draws no root).
/// Returns 0 if no seed does.
inline double limit_for_angle(std::mt19937_64& rng, double angle, std::size_t roots, std::size_t target)
{
    for (unsigned seed = 1; seed <= 1000; ++seed)
    {
        rng.seed(seed);
        auto copy = rng;
        static_cast<void>(std::uniform_int_distribution<std::size_t>(0, 0)(copy));
        const double limit = angle / std::uniform_real_distribution<double>(-1, 1)(copy);
        if (roots != 0 && std::uniform_int_distribution<std::size_t>(0, roots - 1)(copy) != target)
            continue;
        if (limit > 0 && limit <= std::numbers::pi)
            return limit;
    }
    return 0;
}

/// The move mirrors the bead at row 2 (and the rest of a parallel tail) and keeps
/// every bond length and bend.
inline void check_closed_backbone(cpu::Frame& frame, const std::vector<Vec3>& points, double s, bool parallel)
{
    constexpr double tol = sizeof(StorageReal) == 8 ? 1e-8 : 1e-5;
    Vec3 previous;
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        auto expected = points[i];
        if (i == 2 || (parallel && i > 2))
            expected.z() -= 2 * s;
        EXPECT_LE((polymer_point(frame, i) - expected).norm(), tol);
        if (i == 0)
            continue;
        auto b = polymer_point(frame, i) - polymer_point(frame, i - 1);
        EXPECT_NEAR(b.norm(), (points[i] - points[i - 1]).norm(), tol);
        if (i > 1)
        {
            EXPECT_NEAR(previous.normalized().dot(b.normalized()),
                        (points[i - 1] - points[i - 2]).normalized().dot((points[i] - points[i - 1]).normalized()),
                        tol);
        }
        previous = b;
    }
}

// Exact endpoints and unnormalized determinants in mc/metropolis/local_closure.
template <class Move, std::size_t N>
void check_closure(bool singular, bool complete = false)
{
    constexpr bool parallel = N == 6;
    std::array<TagInt, N> path{};
    std::iota(path.begin(), path.end(), 11);
    for (double s : {0.125, -0.125})
    {
        const Vec3 x = Vec3::unit_x();
        const Vec3 y = Vec3::unit_y();
        const Vec3 z = Vec3::unit_z();
        std::vector<Vec3> bonds = parallel ? std::vector<Vec3>{x, {0, 1, s}, x, y + z, z, x}
                                           : std::vector<Vec3>{x, {0, 1, s}, {1, 0, -s}, y, z, x, y};
        if (singular)
        {
            for (std::size_t i = 0; i < bonds.size(); ++i)
                bonds[i] = i % 2 != 0 ? y : x;
        }
        std::vector<Vec3> points{{4, 4, 4}};
        for (const auto& b : bonds)
            points.push_back(points.back() + b);
        MoverHarness h(static_cast<int>(points.size()));
        initialize_polymer(h.frame, points);
        // The archived rational branch has a known Cartesian rank on each side.
        const int forward_count = parallel ? 2 : (s > 0 ? 10 : 8);
        const int reverse_count = parallel ? 2 : (s > 0 ? 8 : 10);
        const int target = parallel ? 1 : (s > 0 ? 7 : 5);
        const std::size_t roots = complete ? forward_count : 0;
        const double limit = limit_for_angle(h.rng, -2 * std::atan(s), roots, target);
        ASSERT_GT(limit, 0);
        ASSERT_LE(limit, std::numbers::pi);
        Move move({path}, limit, complete);
        move.launch(h.launch());
        if (singular)
        {
            EXPECT_FALSE(move.log_proposal_ratio());
            EXPECT_EQ(h.txn.verb(), cpu::mc::Transaction::Verb::None);
            EXPECT_EQ(h.txn.size(), 0u);
            for (int i = 0; i < h.frame.nlocal(); ++i)
                EXPECT_EQ((polymer_point(h.frame, i) - points[i]).norm(), 0);
            return;
        }
        ASSERT_EQ(h.txn.size(), parallel ? 5u : 4u);
        const double forward = parallel ? 7. / 9. : 71. / 55.;
        double ratio = s > 0 ? forward : 1 / forward;
        if (complete)
        {
            EXPECT_EQ(move.forward_count(), forward_count);
            EXPECT_EQ(move.reverse_count(), reverse_count);
            ratio *= static_cast<double>(forward_count) / reverse_count;
            EXPECT_NEAR(std::exp(move.log_proposal_ratio().value_or(std::numeric_limits<double>::quiet_NaN())), ratio,
                        1e-9 * ratio);
        }
        EXPECT_NEAR(std::exp(h.txn.require_log_proposal_ratio()), ratio, 1e-8 * ratio);
        check_closed_backbone(h.frame, points, s, parallel);
    }
}
} // namespace atv_test::montecarlo
