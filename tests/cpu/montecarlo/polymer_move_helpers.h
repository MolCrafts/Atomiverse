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
