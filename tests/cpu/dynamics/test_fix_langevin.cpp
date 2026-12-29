/// @file tests/cpu/dynamics/test_fix_langevin.cpp
/// @brief Unit tests of `cpu::md::FixLangevin` (cpu/dynamics/fix_langevin.h):
///        the force capability it advertises and the noise stream of
///        `launch()` during force initialisation.

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <optional>

#include "atomiverse/core/respa.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/frame/frame.h"

TEST(FixLangevin, LaunchAddsMassScaledDragAtZeroTemperature)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_tag)[0] = 1;
    frame.span(ATV::kAtom_mass)[0] = 3;
    frame.span(ATV::kAtom_vx)[0] = 2;
    frame.span(ATV::kAtom_vy)[0] = -1;
    frame.span(ATV::kAtom_vz)[0] = 4;
    frame.span(ATV::kAtom_fx)[0] = 1;
    frame.span(ATV::kAtom_fy)[0] = 2;
    frame.span(ATV::kAtom_fz)[0] = 3;
    ATV::cpu::Context context;
    ATV::cpu::md::FixLangevin thermostat{0, 0, 2, 0.004, 42};
    thermostat.launch({context, frame, ATV::slot_of(ATV::md::Phase::post_force), 0});
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_fx)[0], -2);
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_fy)[0], 3.5);
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_fz)[0], -3);
}

// The force-initialisation (setup) noise is repeatable, differs from the step
// noise of the same step, and equals the noise of the previous completed step.
TEST(FixLangevin, LaunchDrawsSetupNoiseFromPreviousCompletedStep)
{
    auto force = [](int step, bool initializing, bool respa = false) {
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
        const ATV::md::Respa schedule({2, 3});
        if (respa)
        {
            context.md.respa = &schedule;
            context.md.respa_level = schedule.outermost();
        }
        context.exec.initializing_forces = initializing;
        ATV::cpu::md::FixLangevin thermostat{300.0, 300.0, 100.0, 1.0, 42u};
        thermostat.launch({context, frame, ATV::slot_of(ATV::md::Phase::post_force), step});
        return std::array<double, 3>{frame.span(ATV::kAtom_fx)[0], frame.span(ATV::kAtom_fy)[0],
                                     frame.span(ATV::kAtom_fz)[0]};
    };
    const auto setup = force(0, true);
    EXPECT_EQ(setup, force(0, true));
    EXPECT_NE(setup, force(0, false));
    EXPECT_EQ(setup, force(-1, false));
    for (int completed = 0; completed <= 12; ++completed)
    {
        const auto expected = force(completed - 1, false);
        EXPECT_EQ(force(completed, true, true), expected);
        if (completed)
        {
            EXPECT_EQ(force(completed - 1, false, true), expected);
        }
    }
    EXPECT_EQ(force(7, true), force(6, false));
}

TEST(FixLangevin, SupportsRespaOnOutermostPostForceOnly)
{
    ATV::cpu::md::FixLangevin thermostat{300, 300, 20, 1, 42};
    const auto bindings = thermostat.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings.front().phase, ATV::slot_of(ATV::md::Phase::post_force));
    EXPECT_EQ(bindings.front().order, 500);
    ATV::Plan<ATV::cpu::Component> plan;
    plan.slots.push_back({bindings.front().phase, {{&thermostat}}});
    const ATV::md::Respa schedule({2, 3});
    const auto levels = ATV::md::respa_op_levels(plan, schedule);
    EXPECT_EQ(levels.at(0).at(0), schedule.outermost());
}

TEST(FixLangevin, LaunchRejectsMisplacedRespaKicks)
{
    ATV::cpu::Frame frame(1);
    ATV::cpu::Context context;
    const ATV::md::Respa schedule({2, 3});
    context.md.respa = &schedule;
    ATV::cpu::md::FixLangevin thermostat{100, 300, 20, 1, 42};
    context.md.respa_level = 0;
    const int post = ATV::slot_of(ATV::md::Phase::post_force);
    EXPECT_THROW(thermostat.launch({context, frame, post, 0}), std::invalid_argument);
    context.md.respa_level = schedule.outermost();
    const int pre = ATV::slot_of(ATV::md::Phase::pre_force);
    EXPECT_THROW(thermostat.launch({context, frame, pre, 0}), std::invalid_argument);
}

TEST(FixLangevin, LaunchUsesCompletedOuterStepForRespaRamp)
{
    const int phase = ATV::slot_of(ATV::md::Phase::post_force);
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_tag)[0] = 1;
    frame.span(ATV::kAtom_mass)[0] = 1;
    ATV::cpu::Context context;
    const ATV::md::Respa schedule({4});
    context.md.respa = &schedule;
    context.md.respa_level = schedule.outermost();
    ATV::cpu::md::FixLangevin thermostat{100, 300, 20, 1, 42};
    constexpr auto last = std::numeric_limits<ATV::BigInt>::max();
    thermostat.set_run_span(last - 4, last);
    context.exec.initializing_forces = true;
    thermostat.initialize_forces({context, frame, phase, last - 4});
    EXPECT_EQ(thermostat.T_target(), 100);
    context.exec.initializing_forces = false;
    thermostat.launch({context, frame, phase, last - 4});
    EXPECT_EQ(thermostat.T_target(), 150);
    thermostat.launch({context, frame, phase, last - 1});
    EXPECT_EQ(thermostat.T_target(), 300);
    thermostat.launch({context, frame, phase, last});
    EXPECT_EQ(thermostat.T_target(), 300);
    context.md.respa = nullptr;
    context.md.respa_level = -1;
    thermostat.launch({context, frame, phase, last - 1});
    EXPECT_EQ(thermostat.T_target(), 300);
}

TEST(FixLangevin, LaunchVerletTracksCoolingAcrossSetupAndClampsOutsideSpan)
{
    const int phase = ATV::slot_of(ATV::md::Phase::post_force);
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_tag)[0] = 1;
    frame.span(ATV::kAtom_mass)[0] = 1;
    ATV::cpu::Context context;
    ATV::cpu::md::FixLangevin bath{2, 0, 1, .004, 42};
    bath.set_run_span(3, 11);
    for (int step = 1; step <= 12; ++step)
    {
        if (step == 3 || step == 6 || step == 11)
        {
            context.exec.initializing_forces = true;
            bath.initialize_forces({context, frame, phase, step});
            EXPECT_EQ(bath.T_target(), (11 - step) * .25);
            context.exec.initializing_forces = false;
        }
        bath.launch({context, frame, phase, step});
        EXPECT_EQ(bath.T_target(), step < 3 ? 2. : step >= 10 ? 0. : (10 - step) * .25);
    }
    bath.set_run_span(3, 3);
    bath.launch({context, frame, phase, 9});
    EXPECT_EQ(bath.T_target(), 2);
    ATV::cpu::md::FixLangevin constant{3, std::nullopt, 1, .004, 42};
    constant.set_run_span(3, 11);
    constant.launch({context, frame, phase, 7});
    EXPECT_EQ(constant.T_target(), 3);
}

TEST(FixLangevin, SetTimestepRejectsNonPositiveOrNonFiniteValues)
{
    ATV::cpu::md::FixLangevin thermostat{100, 300, 20, 1, 42};
    for (double dt : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(thermostat.set_timestep(dt), std::invalid_argument);
}

TEST(FixLangevin, ConstructorRejectsOutOfRangeValues)
{
    using ATV::cpu::md::FixLangevin;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(FixLangevin(-1, std::nullopt, 20, 1, 42), std::invalid_argument);
    EXPECT_THROW(FixLangevin(300, -1, 20, 1, 42), std::invalid_argument);
    EXPECT_THROW(FixLangevin(300, nan, 20, 1, 42), std::invalid_argument);
    EXPECT_THROW(FixLangevin(300, 300, 0, 1, 42), std::invalid_argument);
    EXPECT_THROW(FixLangevin(300, 300, 20, 0, 42), std::invalid_argument);
}

TEST(FixLangevin, SetRunSpanRejectsReversedSpan)
{
    ATV::cpu::md::FixLangevin thermostat{100, 300, 20, 1, 42};
    EXPECT_THROW(thermostat.set_run_span(10, 9), std::invalid_argument);
}
