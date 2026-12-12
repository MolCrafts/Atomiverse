/// @file tests/cpu/record/test_timing_report.cpp
/// @brief Unit tests of the free functions of cpu/record/timing_report.h:
///        the cross-rank reduce of a TimerRegistry (single rank).

#include <gtest/gtest.h>

#include "atomiverse/core/timer.h"
#include "atomiverse/cpu/driver/step_timing.h"
#include "atomiverse/cpu/record/timing_report.h"

using namespace ATV;
using cpu::md::StepTiming;

namespace {
int handle(TimerRegistry& r, const char* name, int phase) {
    return r.register_op(TimerKey{
        name, phase, static_cast<int>(StepTiming::classify(name)), ""});
}
} // namespace

TEST(TimingReport, ReduceTimingReturnsSingleRankStatistics) {
    TimerRegistry r;
    r.set_enabled(true);
    r.record(handle(r, "lj", 2), 4.0);            // Pair
    r.record(handle(r, "harmonic_bond", 2), 1.0); // Bond
    r.set_loop(5.0, 100, 250);
    r.tick_step();

    const auto rep = cpu::md::reduce_timing(r);
    EXPECT_EQ(rep.ranks, 1);
    // Ghost rows are reduced beside owned rows: halo over-forwarding is
    // visible here before it is visible as Comm seconds.
    EXPECT_EQ(rep.nlocal_min, 100);
    EXPECT_EQ(rep.nlocal_max, 100);
    EXPECT_EQ(rep.nghost_min, 250);
    EXPECT_EQ(rep.nghost_max, 250);
    EXPECT_DOUBLE_EQ(rep.nghost_avg, 250.0);
    EXPECT_DOUBLE_EQ(rep.sections[StepTiming::Pair].avg_s, 4.0);
    EXPECT_DOUBLE_EQ(rep.sections[StepTiming::Pair].min_s, 4.0);
    EXPECT_DOUBLE_EQ(rep.sections[StepTiming::Pair].max_s, 4.0);
    EXPECT_NEAR(rep.sections[StepTiming::Pair].pct_total, 80.0, 1e-9);
    EXPECT_NEAR(rep.sections[StepTiming::Bond].pct_total, 20.0, 1e-9);
    EXPECT_DOUBLE_EQ(rep.loop_avg, 5.0);
    EXPECT_EQ(rep.nlocal_min, 100);
    EXPECT_EQ(rep.nlocal_max, 100);
}
