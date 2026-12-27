#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "mc_test_helpers.h"

namespace atv_test::montecarlo {

inline void initialize_polymer(ATV::cpu::Frame& frame,
                               const std::vector<ATV::Vec3>& points) {
    using namespace ATV;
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

template <class Move>
void check_cbmc_coordinates(Move& move, int expected_calls) {
    using namespace ATV;
    MoverHarness harness(7);
    harness.rng.seed(191);
    auto& frame = harness.frame;
    auto& txn = harness.txn;
    initialize_polymer(frame, {{29.9, 5, 5},
                               {0.4, 5, 5},
                               {1, 5, 5},
                               {2, 5, 5},
                               {0.4, 6, 5},
                               {0.4, 7, 5},
                               {1, 4, 5}});
    frame.span(kAtom_num_bond)[3] = 0;
    frame.span(kAtom_num_bond)[5] = 0;
    frame.add_bond(12, 15, 0);
    frame.add_bond(13, 17, 0);
    frame.span(kAtom_image)(1, 0) = 1;
    frame.span(kAtom_image)(5, 1) = -2;
    const auto before = frame;
    int calls = 0;
    bool invalidate = false;
    const std::function<AccReal()> score = [&]() -> AccReal {
        ++calls;
        EXPECT_EQ(txn.size(), 2u);
        for (int i : {0, 3, 4, 5, 6}) {
            EXPECT_EQ(frame.span(kAtom_x)[i], before.span(kAtom_x)[i]);
            EXPECT_EQ(frame.span(kAtom_y)[i], before.span(kAtom_y)[i]);
            EXPECT_EQ(frame.span(kAtom_z)[i], before.span(kAtom_z)[i]);
            for (int d = 0; d < 3; ++d)
                EXPECT_EQ(frame.span(kAtom_image)(i, d),
                          before.span(kAtom_image)(i, d));
        }
        return invalidate ? std::numeric_limits<AccReal>::infinity() : 0;
    };
    harness.ctx.mc.evaluate_trial = &score;
    move.launch(harness.launch());
    EXPECT_EQ(calls, expected_calls);
    EXPECT_TRUE(std::isfinite(txn.require_log_proposal_ratio()));
    txn.rollback(frame);
    for (int i : {1, 2}) {
        EXPECT_EQ(frame.span(kAtom_x)[i], before.span(kAtom_x)[i]);
        EXPECT_EQ(frame.span(kAtom_y)[i], before.span(kAtom_y)[i]);
        EXPECT_EQ(frame.span(kAtom_z)[i], before.span(kAtom_z)[i]);
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(frame.span(kAtom_image)(i, d),
                      before.span(kAtom_image)(i, d));
    }
    if (expected_calls > 0) {
        invalidate = true;
        move.launch(harness.launch());
        EXPECT_EQ(txn.verb, cpu::mc::Transaction::Verb::None);
        EXPECT_EQ(frame.span(kAtom_image)(1, 0), 1);
        EXPECT_EQ(frame.span(kAtom_x)[1], before.span(kAtom_x)[1]);
    }
}

template <class Move>
void check_cbmc_trees(bool bridge) {
    using namespace ATV;
    MoverHarness h(9);
    auto& f = h.frame;
    initialize_polymer(f, {{29.8, 5, 5},
                           {0.4, 5, 5},
                           {1, 5, 5},
                           {1.6, 5, 5},
                           {0.4, 6, 5},
                           {0.4, 7, 5},
                           {1, 4, 5},
                           {0.01, 5, 6},
                           {29.8, 6, 5}});
    for (int row : {3, 5, 6, 7})
        f.span(kAtom_num_bond)[row] = 0;
    f.add_bond(12, 15, 0);
    f.add_bond(13, 17, 0);
    f.add_bond(12, 18, 0);
    f.add_bond(11, 19, 0);
    f.build_special_list();
    f.span(kAtom_image)(5, 1) = -2;
    auto before = f;
    const int owner[] = {-1, 1, 2, bridge ? -1 : 2, 1, 1, 2, 1, -1};
    bool crossed = false;
    auto check = [&](bool restored) {
        for (int i = 0; i < f.nlocal(); ++i) {
            const int root = owner[i];
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                auto delta = [&](int row) {
                    return f.span(key)[row] - before.span(key)[row]
                           + 30.0
                                 * (f.span(kAtom_image)(row, d)
                                    - before.span(kAtom_image)(row, d));
                };
                if (restored || root < 0) {
                    EXPECT_EQ(f.span(key)[i], before.span(key)[i]);
                    EXPECT_EQ(f.span(kAtom_image)(i, d),
                              before.span(kAtom_image)(i, d));
                } else {
                    EXPECT_NEAR(delta(i), delta(root), 1e-5);
                    if (i != root
                        && f.span(kAtom_image)(i, d)
                               != before.span(kAtom_image)(i, d))
                        crossed = true;
                }
                EXPECT_EQ(f.span(kAtom_nspecial)(i, d),
                          before.span(kAtom_nspecial)(i, d));
                ++d;
            }
            EXPECT_EQ(f.span(kAtom_tag)[i], before.span(kAtom_tag)[i]);
            EXPECT_EQ(f.span(kAtom_type)[i], before.span(kAtom_type)[i]);
            EXPECT_EQ(f.span(kAtom_num_bond)[i],
                      before.span(kAtom_num_bond)[i]);
            for (int j = 0; j < before.span(kAtom_num_bond)[i]; ++j) {
                EXPECT_EQ(f.span(kAtom_bond_atom)(i, j),
                          before.span(kAtom_bond_atom)(i, j));
                EXPECT_EQ(f.span(kAtom_bond_type)(i, j),
                          before.span(kAtom_bond_type)(i, j));
            }
            for (int j = 0; j < before.span(kAtom_nspecial)(i, 2); ++j)
                EXPECT_EQ(f.span(kAtom_special)(i, j),
                          before.span(kAtom_special)(i, j));
        }
    };
    int calls = 0;
    bool invalid = false, fail = false;
    const std::function<AccReal()> score = [&]() -> AccReal {
        ++calls;
        check(false);
        if (fail)
            throw std::runtime_error("trial energy failed");
        return invalid ? std::numeric_limits<AccReal>::infinity() : 0;
    };
    h.ctx.mc.evaluate_trial = &score;
    std::vector<TagInt> path{11, 12, 13};
    if (bridge)
        path.push_back(14);
    for (double bias : {0., 1.}) {
        Move move({path}, 2, 0.3, bias, true);
        static_cast<cpu::Component&>(move).build({h.ctx, f});
        const auto capacity = h.txn.patch().capacity();
        EXPECT_GE(capacity, f.nlocal());
        h.rng.seed(191);
        move.launch(h.launch());
        EXPECT_EQ(h.txn.patch().capacity(), capacity);
        EXPECT_EQ(calls, bias == 0 ? 0 : 8);
        EXPECT_EQ(h.txn.size(), bridge ? 6u : 7u);
        check(false);
        ASSERT_NE(move.last_proposal(), nullptr);
        EXPECT_EQ(move.last_proposal()->log_ratio,
                  h.txn.require_log_proposal_ratio());
        h.txn.rollback(f);
        check(true);
        if (bias > 0) {
            // A reused snapshot must reflect the next attempt's starting state.
            f.span(kAtom_x)[5] += 0.125;
            f.span(kAtom_image)(5, 1) += 1;
            before = f;
            fail = true;
            EXPECT_THROW(move.launch(h.launch()), std::runtime_error);
            EXPECT_EQ(move.last_proposal(), nullptr);
            h.txn.rollback(f); // MC owns exception rollback.
            check(true);
            fail = false;
            invalid = true;
            move.launch(h.launch());
            EXPECT_EQ(move.last_proposal(), nullptr);
            EXPECT_EQ(h.txn.verb, cpu::mc::Transaction::Verb::None);
            check(true);
        }
    }
    EXPECT_TRUE(crossed);
    for (int other : {11, 13, 12, 15, 16}) {
        // A fixed anchor, a second owner, a cycle, a duplicate and a self-loop.
        f.add_bond(16, other, 0);
        Move move({path}, 2, 0.3, 1, true);
        EXPECT_THROW(move.launch(h.launch()), std::invalid_argument);
        EXPECT_EQ(h.txn.size(), 0u);
        f = before;
        check(true);
    }
}

template <class Move>
void check_cbmc_invalid_edges() {
    using namespace ATV;
    MoverHarness harness(4);
    auto& frame = harness.frame;
    initialize_polymer(frame, {{1, 1, 1}, {2, 1, 1}, {3, 1, 1}, {4, 1, 1}});
    const std::function<AccReal()> score = [] { return 0; };
    harness.ctx.mc.evaluate_trial = &score;
    Move move({{11, 12, 13, 14}}, 1, 1, 0);
    frame.span(kAtom_num_bond)[2] = 0;
    frame.add_bond(12, 14, 0);
    EXPECT_THROW(move.launch(harness.launch()), std::invalid_argument);
    frame.add_bond(13, 14, 0);
    EXPECT_THROW(move.launch(harness.launch()), std::invalid_argument);
    frame.span(kAtom_num_bond)[1] = 1;
    frame.add_bond(11, 12, 0);
    EXPECT_THROW(move.launch(harness.launch()), std::invalid_argument);
}

} // namespace atv_test::montecarlo
