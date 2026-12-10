/// @file tests/cpu/dynamics/test_fix_langevin.cpp
/// @brief Unit tests of `cpu::md::FixLangevin` (cpu/dynamics/fix_langevin.h):
///        the force capability it advertises and the noise stream of
///        `launch()` during force initialisation.

#include <gtest/gtest.h>

#include <array>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/frame/frame.h"

TEST(FixLangevin, ProvidesForceIsTrue) {
    ATV::cpu::md::FixLangevin langevin{300.0, 300.0, 100.0, 1.0, 1};
    EXPECT_TRUE(langevin.provides_force());
}

// The force-initialisation (setup) noise is repeatable, differs from the step
// noise of the same step, and equals the noise of the previous completed step.
TEST(FixLangevin, LaunchDrawsSetupNoiseFromPreviousCompletedStep) {
    auto force = [](int step, bool initializing) {
        ATV::cpu::Frame frame(1);
        frame.span(ATV::kAtom_mass)[0] = 1.0;
        frame.span(ATV::kAtom_tag)[0] = 7;
        frame.span(ATV::kAtom_vx)[0] = 0.0;
        frame.span(ATV::kAtom_vy)[0] = 0.0;
        frame.span(ATV::kAtom_vz)[0] = 0.0;
        frame.span(ATV::kAtom_fx)[0] = 0.0;
        frame.span(ATV::kAtom_fy)[0] = 0.0;
        frame.span(ATV::kAtom_fz)[0] = 0.0;
        ATV::cpu::Context context;
        context.exec.initializing_forces = initializing;
        ATV::cpu::md::FixLangevin thermostat{300.0, 300.0, 100.0, 1.0, 42u};
        thermostat.launch({context, frame, 0, step});
        return std::array<double, 3>{frame.span(ATV::kAtom_fx)[0],
                                     frame.span(ATV::kAtom_fy)[0],
                                     frame.span(ATV::kAtom_fz)[0]};
    };
    const auto setup = force(0, true);
    EXPECT_EQ(setup, force(0, true));
    EXPECT_NE(setup, force(0, false));
    EXPECT_EQ(setup, force(-1, false));
    EXPECT_EQ(force(7, true), force(6, false));
}
