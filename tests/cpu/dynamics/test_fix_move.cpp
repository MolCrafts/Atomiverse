/// @file tests/cpu/dynamics/test_fix_move.cpp
/// @brief Unit tests of `cpu::md::FixMove` (cpu/dynamics/fix_move.h):
///        `set_timestep()` and the tag-keyed origins of `launch()`.
///
/// The published-timestep check is shared with the other timestep consumers
/// in `timestep_helpers.h`.

#include <gtest/gtest.h>

#include <limits>
#include <numbers>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/timestep_helpers.h"

using namespace ATV;

TEST(FixMove, ConstructorRejectsNonfiniteVelocityOrTimestep)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cpu::md::FixMove(nan, 0, 0, 7, 0.5), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixMove(1, 0, 0, 7, 0.0), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixMove(1, 0, 0, 7, nan), std::invalid_argument);
}

TEST(FixMove, SetTimestepReplacesConstructorTimestep)
{
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::FixMove(0.1, 0.2, 0.3, 7, dt); }, md::Phase::initial_integrate);
}

// Origins follow atom tags across a row permutation, the post_force launch
// with forces not requested leaves forces alone, and an unknown tag throws.
TEST(FixMove, LaunchFollowsTagsAcrossRowPermutation)
{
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
    EXPECT_EQ(frame.span(kAtom_x)[0], 6);
    EXPECT_EQ(frame.span(kAtom_x)[1], 4);
    frame.span(kAtom_fx)[0] = frame.span(kAtom_fx)[1] = 99;
    move.launch({context, frame, slot_of(md::Phase::post_force), 3, false, false});
    EXPECT_EQ(frame.span(kAtom_fx)[0], 99);
    EXPECT_EQ(frame.span(kAtom_fx)[1], 99);
    frame.span(kAtom_tag)[1] = 33;
    EXPECT_THROW(move.launch({context, frame, slot_of(md::Phase::initial_integrate), 4}), std::runtime_error);
    move.destroy({context, frame});
}

TEST(FixMove, BuildRejectsEmptyDuplicateOrMissingSelectionData)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    cpu::md::FixMove move(1, 2, 3, 7, .5);
    EXPECT_THROW(move.build({ctx, f}), std::runtime_error);
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 7;
    f.span(kAtom_tag)[0] = f.span(kAtom_tag)[1] = 11;
    EXPECT_THROW(move.build({ctx, f}), std::invalid_argument);
    f.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(move.build({ctx, f}), cpu::column_error);
}

TEST(FixMove, InitializeForcesProjectsSelectionAndKeepsFirstStepOrigin)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 7;
    f.span(kAtom_tag)[0] = 11;
    f.span(kAtom_z)[0] = 9.75;
    f.span(kAtom_image)(0, 2) = -1;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        f.span(key)[0] = f.span(key)[1] = 9;
    cpu::md::FixMove move(0, 0, 1, 7, .5);
    move.build({ctx, f});
    const auto post = slot_of(md::Phase::post_force);
    const auto drift = slot_of(md::Phase::initial_integrate);
    move.initialize_forces({ctx, f, post, 12});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        EXPECT_EQ(f.span(key)[0], 0);
        EXPECT_EQ(f.span(key)[1], 9);
    }
    move.launch({ctx, f, drift, 12});
    EXPECT_EQ(f.span(kAtom_z)[0], 10.25);
    EXPECT_EQ(move.last_z(), .25);
    f.span(kAtom_z)[0] = .25;
    f.span(kAtom_image)(0, 2) = 0;
    move.initialize_forces({ctx, f, post, 13});
    move.launch({ctx, f, drift, 13});
    EXPECT_EQ(f.span(kAtom_z)[0], .75);
    EXPECT_EQ(move.last_z(), .75);
}

TEST(FixMove, BuildRequiresClockUnlessSupplied)
{
    cpu::Context context;
    cpu::Frame frame(1);
    frame.span(kAtom_type)[0] = 0;
    cpu::md::FixMove motion(1, 0, 0, 0);
    EXPECT_TRUE(motion.timestep_required());
    EXPECT_FALSE(motion.timestep().has_value());
    EXPECT_THROW(motion.build({context, frame}), std::runtime_error);
    motion.set_timestep(0.25);
    EXPECT_FALSE(motion.timestep_required());
    EXPECT_EQ(motion.timestep(), 0.25);
    EXPECT_NO_THROW(motion.build({context, frame}));
}

TEST(FixMove, ConstructorRejectsInvalidRotation)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 3> axis{1, 2, 2};
    EXPECT_THROW(cpu::md::FixMove({0, nan, 0}, axis, 1, 7, .5), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixMove({}, {0, 0, inf}, 1, 7, .5), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixMove({0, 0, 0}, {0, 0, 0}, 1, 7, .5), std::invalid_argument);
    for (double period : {0., -1., nan, inf, std::numeric_limits<double>::denorm_min()})
        EXPECT_THROW(cpu::md::FixMove({}, axis, period, 7, .5), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixMove({}, axis, 1, 7, 0), std::invalid_argument);
}

TEST(FixMove, SetTimestepControlsRotationPhase)
{
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::FixMove({0, 0, 0}, {1, 2, 2}, 8, 7, dt); }, md::Phase::initial_integrate);
}

TEST(FixMove, LaunchRotatesUnwrappedOriginsByTagFromSetupStep)
{
    // A right-handed quarter turn about z maps (1,0,z) to (0,1,z),
    // with v = (-pi/2,0,0) for a period of four time units.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_tag)[0] = 11;
    frame.span(kAtom_tag)[1] = 22;
    frame.span(kAtom_type)[0] = frame.span(kAtom_type)[1] = 7;
    frame.span(kAtom_x)[0] = 9;
    frame.span(kAtom_x)[1] = 8;
    frame.span(kAtom_image)(0, 0) = frame.span(kAtom_image)(1, 0) = -1;
    frame.span(kAtom_image)(1, 2) = 1;
    frame.span(kAtom_z)[1] = 3;
    cpu::Context context;
    cpu::md::FixMove move({-2, 0, 0}, {0, 0, 2}, 4, 7, 1);
    move.build({context, frame});
    move.initialize_forces({context, frame, slot_of(md::Phase::post_force), 17});
    const auto original = frame;
    frame.copy_row_from(original, 0, 1);
    frame.copy_row_from(original, 1, 0);
    move.launch({context, frame, slot_of(md::Phase::initial_integrate), 17});
    EXPECT_DOUBLE_EQ(move.last_z(), 13);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[0], 3);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 8);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[0], 0);
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
        EXPECT_DOUBLE_EQ(frame.span(key)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[1], 8);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[1], 1);
    EXPECT_NEAR(frame.span(kAtom_vx)[1], -std::numbers::pi / 2, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_vy)[1], 0, 1e-12);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_vz)[1], 0);

    // After a change from dt=1 to dt=2, the second drift completes
    // three quarters of a turn. A force refresh must keep the origin.
    context.md.clock = {18, 18.0};
    move.set_timestep(2);
    move.initialize_forces({context, frame, slot_of(md::Phase::post_force), 18});
    move.launch({context, frame, slot_of(md::Phase::initial_integrate), 18});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[1], 8);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[1], -1);
    EXPECT_NEAR(frame.span(kAtom_vx)[1], std::numbers::pi / 2, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_vy)[1], 0, 1e-12);
}
