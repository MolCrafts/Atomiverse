/// @file tests/cpu/gpw/stages/test_gpw_converged.cpp
/// @brief Unit tests of `cpu::gpw::GpwConverged` (cpu/gpw/stages/gpw_converged.h):
///        the GPW SCF convergence criterion binds to the `gpw::Phase::check`
///        slot.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/stages/gpw_converged.h"

using ATV::cpu::gpw::GpwConverged;

TEST(GpwConverged, DefaultBindingsTargetCheckPhase) {
    bool skip = false;
    GpwConverged crit(skip);
    const auto bindings = crit.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::check));
}

TEST(GpwConverged, VerdictReadsCurrentGateOnEveryPoll) {
    bool skip = false;
    GpwConverged criterion(skip, /*respect_nostop=*/false);
    ATV::cpu::Frame frame(1);
    ATV::cpu::Context context;
    ATV::ConvergenceMetrics metrics;
    const ATV::cpu::LoopState state{0, frame, context, metrics};
    EXPECT_EQ(criterion.verdict(state), ATV::Verdict::Continue);
    skip = true;
    EXPECT_EQ(criterion.verdict(state), ATV::Verdict::Converged);
    skip = false;
    EXPECT_EQ(criterion.verdict(state), ATV::Verdict::Continue);
}
