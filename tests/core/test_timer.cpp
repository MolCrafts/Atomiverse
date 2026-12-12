/// @file tests/core/test_timer.cpp
/// @brief Unit tests of core/timer.h: the class `TimerRegistry`
///        (`register_op`, `record`, `rollup_by_category`, `set_loop`,
///        `tick_step`, `reset`) and the class `ScopedTimer`.
///        `cpu::md::StepTiming::classify` only builds the category ids.

#include <cstddef>

#include <gtest/gtest.h>

#include "atomiverse/core/timer.h"
#include "atomiverse/cpu/driver/step_timing.h"

using namespace ATV;
using cpu::md::StepTiming;

namespace {

int handle(TimerRegistry& r, const char* name, int phase) {
    return r.register_op(TimerKey{
        name, phase, static_cast<int>(StepTiming::classify(name)), ""});
}

/// Handles of four operations of four categories, registered in `r`.
struct Ops {
    int lj, bond, vv, pp;
};

Ops record_one_step(TimerRegistry& r) {
    r.set_enabled(true);
    const Ops h{handle(r, "lj", 2),              // Pair
                handle(r, "harmonic_bond", 2),   // Bond
                handle(r, "velocity_verlet", 0), // Modify
                handle(r, "pppm", 2)};           // Kspace
    r.record(h.lj, 1.0);
    r.record(h.lj, 3.0); // Pair total 4.0, 2 calls, min1 max3
    r.record(h.bond, 0.5);
    r.record(h.vv, 0.25);
    r.record(h.pp, 2.0);
    r.set_loop(5.0, 1234, 5678);
    r.tick_step();
    return h;
}

} // namespace

// ── TimerRegistry ─────────────────────────────────────────────────────────

TEST(TimerRegistry, RollupByCategoryAccumulatesRecordedSamples) {
    TimerRegistry r;
    record_one_step(r);
    const auto roll = r.rollup_by_category();
    // Rollup is sized to (max registered category id + 1), not full enum.
    ASSERT_GT(roll.size(), static_cast<std::size_t>(StepTiming::Modify));
    EXPECT_DOUBLE_EQ(roll[StepTiming::Pair].total_s, 4.0);
    EXPECT_EQ(roll[StepTiming::Pair].calls, 2u);
    EXPECT_DOUBLE_EQ(roll[StepTiming::Pair].min_s, 1.0);
    EXPECT_DOUBLE_EQ(roll[StepTiming::Pair].max_s, 3.0);
    EXPECT_DOUBLE_EQ(roll[StepTiming::Bond].total_s, 0.5);
    EXPECT_DOUBLE_EQ(roll[StepTiming::Modify].total_s, 0.25);
    EXPECT_DOUBLE_EQ(roll[StepTiming::Kspace].total_s, 2.0);
}

TEST(TimerRegistry, SetLoopAndTickStepRecordLoopTotals) {
    TimerRegistry r;
    record_one_step(r);
    EXPECT_DOUBLE_EQ(r.loop_seconds(), 5.0);
    EXPECT_EQ(r.nlocal(), 1234);
    EXPECT_EQ(r.steps(), 1u);
}

TEST(TimerRegistry, ResetClearsSamplesButKeepsHandles) {
    TimerRegistry r;
    const Ops h = record_one_step(r);
    r.reset();
    EXPECT_EQ(r.steps(), 0u);
    EXPECT_DOUBLE_EQ(r.loop_seconds(), 0.0);
    // handles preserved across reset
    r.record(h.lj, 2.0);
    EXPECT_DOUBLE_EQ(r.rollup_by_category()[StepTiming::Pair].total_s, 2.0);
}

TEST(TimerRegistry, RegisterOpReturnsSameHandleForSameKeyAndKeepsSamples) {
    TimerRegistry registry;
    const int original = registry.register_op({"lj", 3, 0, ""});
    registry.record(original, 1.25);
    for (int i = 0; i < 100; ++i)
        EXPECT_EQ(registry.register_op({"lj", 3, 0, ""}), original);
    ASSERT_EQ(registry.keys().size(), 1u);
    EXPECT_DOUBLE_EQ(registry.per_component()[original].total_s, 1.25);
    EXPECT_EQ(registry.per_component()[original].calls, 1u);
    EXPECT_NE(registry.register_op({"lj", 4, 0, ""}), original);
    EXPECT_NE(registry.register_op({"lj", 3, 1, ""}), original);
    EXPECT_NE(registry.register_op({"lj", 3, 0, "inner"}), original);
    EXPECT_NE(registry.register_op({"other", 3, 0, ""}), original);
    EXPECT_EQ(registry.keys().size(), 5u);
}

// ── ScopedTimer ───────────────────────────────────────────────────────────

TEST(ScopedTimer, DestructorRecordsOnlyWhenRegistryEnabled) {
    TimerRegistry off;
    {
        ScopedTimer st(&off, "region", 2, 0);
    }
    EXPECT_TRUE(off.scoped().empty());

    TimerRegistry on;
    on.set_enabled(true);
    {
        ScopedTimer st(&on, "region", 2, 0);
        volatile double x = 0;
        for (int i = 0; i < 100000; ++i)
            x += i; // burn a little time
        (void)x;
    }
    ASSERT_EQ(on.scoped().count("region"), 1u);
    EXPECT_EQ(on.scoped().at("region").calls, 1u);
}
