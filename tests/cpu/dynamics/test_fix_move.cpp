/// @file tests/cpu/dynamics/test_fix_move.cpp
/// @brief Unit tests of `cpu::md::FixMove` (cpu/dynamics/fix_move.h):
///        `set_timestep()` and the tag-keyed origins of `launch()`.
///
/// The published-timestep check is shared with the other timestep consumers
/// in `timestep_helpers.h`.

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/timestep_helpers.h"

using namespace ATV;

TEST(FixMove, SetTimestepReplacesConstructorTimestep) {
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::FixMove(0.1, 0.2, 0.3, 7, dt); },
        md::Phase::initial_integrate);
}

// Origins follow atom tags across a row permutation, the post_force launch
// with forces not requested leaves forces alone, and an unknown tag throws.
TEST(FixMove, LaunchFollowsTagsAcrossRowPermutation) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_tag)[0] = 11;
    frame.span(kAtom_tag)[1] = 22;
    frame.span(kAtom_type)[0] = frame.span(kAtom_type)[1] = 7;
    frame.span(kAtom_x)[0] = 2;
    frame.span(kAtom_x)[1] = 4;
    cpu::Context context;
    cpu::md::FixMove move(1, 0, 0, 7, 0.5);
    move.build({context, frame});
    const auto original = frame;
    frame.copy_row_from(original, 0, 1);
    frame.copy_row_from(original, 1, 0);
    move.launch({context, frame, slot_of(md::Phase::initial_integrate), 3});
    EXPECT_EQ(frame.span(kAtom_x)[0], 5.5);
    EXPECT_EQ(frame.span(kAtom_x)[1], 3.5);
    frame.span(kAtom_fx)[0] = frame.span(kAtom_fx)[1] = 99;
    move.launch(
        {context, frame, slot_of(md::Phase::post_force), 3, false, false});
    EXPECT_EQ(frame.span(kAtom_fx)[0], 99);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 99);
    frame.span(kAtom_tag)[1] = 33;
    EXPECT_THROW(
        move.launch({context, frame, slot_of(md::Phase::initial_integrate), 4}),
        std::runtime_error);
    move.destroy({context, frame});
}
