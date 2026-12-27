#pragma once
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "mc_test_helpers.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace ATV;
Vec3 polymer_point(cpu::Frame& frame, int i) {
    return {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
            frame.span(kAtom_z)[i]};
}

void initialize_polymer(cpu::Frame& frame, const std::vector<Vec3>& points) {
    frame.box = cpu::Box::cubic(30);
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kAtom_tag)[i] = i + 11;
        frame.span(kAtom_x)[i] = points[i].x();
        frame.span(kAtom_y)[i] = points[i].y();
        frame.span(kAtom_z)[i] = points[i].z();
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int i = 1; i < frame.nlocal(); ++i)
        frame.add_bond(i + 10, i + 11, 0);
    frame.build_special_list();
}

// Exact endpoints and unnormalized determinants in mc/metropolis/local_closure.
template <class Move, std::size_t N>
void check_local_closure(bool singular) {
    constexpr bool parallel = N == 6;
    std::array<TagInt, N> path{};
    std::iota(path.begin(), path.end(), 11);
    for (double s : {0.125, -0.125}) {
        const Vec3 x = Vec3::unit_x(), y = Vec3::unit_y(), z = Vec3::unit_z();
        std::vector<Vec3> bonds =
            parallel ? std::vector<Vec3>{x, {0, 1, s}, x, y + z, z, x}
                     : std::vector<Vec3>{x, {0, 1, s}, {1, 0, -s}, y, z, x, y};
        if (singular)
            for (std::size_t i = 0; i < bonds.size(); ++i)
                bonds[i] = i % 2 ? y : x;
        std::vector<Vec3> points{{4, 4, 4}};
        for (auto b : bonds)
            points.push_back(points.back() + b);
        atv_test::montecarlo::MoverHarness h(points.size());
        initialize_polymer(h.frame, points);
        // Condition only on driver sign and an admissible maximum angle.
        double limit = 0;
        for (unsigned seed = 1; seed <= 100; ++seed) {
            h.rng.seed(seed);
            auto copy = h.rng;
            std::uniform_int_distribution<std::size_t>(0, 0)(copy);
            limit = -2 * std::atan(s)
                    / std::uniform_real_distribution<double>(-1, 1)(copy);
            if (limit > 0 && limit <= std::numbers::pi)
                break;
        }
        ASSERT_GT(limit, 0);
        ASSERT_LE(limit, std::numbers::pi);
        Move move({path}, limit);
        move.launch(h.launch());
        if (singular) {
            EXPECT_EQ(h.txn.verb, cpu::mc::Transaction::Verb::None);
            EXPECT_EQ(h.txn.size(), 0u);
            for (int i = 0; i < h.frame.nlocal(); ++i)
                EXPECT_EQ((polymer_point(h.frame, i) - points[i]).norm(), 0);
            return;
        }
        ASSERT_EQ(h.txn.size(), parallel ? 5u : 4u);
        const double forward = parallel ? 7. / 9. : 71. / 55.;
        const double ratio = s > 0 ? forward : 1 / forward;
        EXPECT_NEAR(std::exp(h.txn.require_log_proposal_ratio()), ratio,
                    1e-8 * ratio);
        constexpr double tol = sizeof(StorageReal) == 8 ? 1e-8 : 1e-5;
        Vec3 previous;
        for (int i = 0; i < h.frame.nlocal(); ++i) {
            auto expected = points[i];
            if (i == 2 || (parallel && i > 2))
                expected.z() -= 2 * s;
            EXPECT_LE((polymer_point(h.frame, i) - expected).norm(), tol);
            if (i == 0)
                continue;
            auto b = polymer_point(h.frame, i) - polymer_point(h.frame, i - 1);
            EXPECT_NEAR(b.norm(), bonds[i - 1].norm(), tol);
            if (i > 1)
                EXPECT_NEAR(
                    previous.normalized().dot(b.normalized()),
                    bonds[i - 2].normalized().dot(bonds[i - 1].normalized()),
                    tol);
            previous = b;
        }
    }
}
} // namespace
