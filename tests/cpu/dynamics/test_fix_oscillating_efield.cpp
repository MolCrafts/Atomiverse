/// @file tests/cpu/dynamics/test_fix_oscillating_efield.cpp
/// @brief Unit tests of `cpu::md::FixOscillatingEfield`
///        (cpu/dynamics/fix_oscillating_efield.h): the schedule E(t) of
///        `field_z()`, `set_timestep()`, and the force F = qE and energy U
///        of one `launch()`.
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/force_revision_helpers.h"
#include "cpu/dynamics/timestep_helpers.h"

using namespace ATV;

namespace
{

cpu::Frame two_ions()
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 1.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 3.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -1.0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0.0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0.0;
    return f;
}

} // namespace

TEST(FixOscillatingEfield, FieldZFollowsCosineSchedule)
{
    // T = 1000 fs, dt = 1 fs → period in steps = 1000
    cpu::md::FixOscillatingEfield osc(/*Ex0=*/0.0, /*Ey0=*/0.0, /*Ez0=*/0.2,
                                      /*period=*/1000.0, /*dt=*/1.0);
    EXPECT_NEAR(osc.field_z(0), 0.2, 1e-15);
    EXPECT_NEAR(osc.field_z(250), 0.0, 1e-12);  // T/4
    EXPECT_NEAR(osc.field_z(500), -0.2, 1e-15); // T/2
    EXPECT_NEAR(osc.field_z(750), 0.0, 1e-12);  // 3T/4
    EXPECT_NEAR(osc.field_z(1000), 0.2, 1e-15); // T
    EXPECT_NEAR(osc.field_z(125), 0.2 * std::cos(2.0 * M_PI * 125.0 / 1000.0), 1e-15);
}

TEST(FixOscillatingEfield, FieldQueriesProjectFixedStepsWhileLastFieldUsesElapsedTime)
{
    auto f = two_ions();
    cpu::Context ctx;
    cpu::md::FixOscillatingEfield osc(1., -2., 3., 2., 0.5);
    osc.launch({ctx, f, slot_of(md::Phase::post_force), 0});
    ctx.md.clock = {1, 0.5};
    osc.set_timestep(0.4);
    // The applied field at T/4 stays zero. Fixed-step projections use the new interval.
    EXPECT_NEAR(osc.last_Ex(), 0., 1e-15);
    EXPECT_NEAR(osc.last_Ey(), 0., 1e-15);
    EXPECT_NEAR(osc.last_Ez(), 0., 1e-15);
    const double projected = std::cos(0.4 * M_PI);
    EXPECT_NEAR(osc.field_x(1), projected, 1e-15);
    EXPECT_NEAR(osc.field_y(1), -2 * projected, 1e-15);
    EXPECT_NEAR(osc.field_z(1), 3 * projected, 1e-15);
    osc.launch({ctx, f, slot_of(md::Phase::post_force), 1});
    EXPECT_NEAR(osc.last_Ex(), std::cos(0.9 * M_PI), 1e-15);
}

TEST(FixOscillatingEfield, LaunchAppliesForceAndEnergyOfStepField)
{
    auto f = two_ions();
    // Place charges on z so U is non-trivial with Ez only.
    f.span(kAtom_z)[0] = 2.0;
    f.span(kAtom_z)[1] = 4.0;
    const double Ez0 = 0.5;
    const double period = 1000.0;
    const double dt = 1.0;
    const int step = 125;
    const double Ez = Ez0 * std::cos(2.0 * M_PI * static_cast<double>(step) * dt / period);

    cpu::Context ctx;
    cpu::md::FixOscillatingEfield osc(0.0, 0.0, Ez0, period, dt);
    osc.launch({ctx, f, /*stage=*/0, step});

    EXPECT_NEAR(osc.last_Ez(), Ez, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 1.0 * Ez, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[1], -1.0 * Ez, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-15);
    // U = -q0*Ez*z0 - q1*Ez*z1 = -1*Ez*2 - (-1)*Ez*4 = -2 Ez + 4 Ez = 2 Ez
    EXPECT_NEAR(f.meta.get(kEnergy), 2.0 * Ez, 1e-15);
    EXPECT_NEAR(osc.last_energy(), 2.0 * Ez, 1e-15);
}

TEST(FixOscillatingEfield, FieldZAppliesPhaseShift)
{
    cpu::md::FixOscillatingEfield osc(0.0, 0.0, 1.0, 1000.0, 1.0,
                                      /*phase=*/M_PI / 2.0);
    // cos(0 + π/2) = 0 at step 0
    EXPECT_NEAR(osc.field_z(0), 0.0, 1e-15);
    // cos(2π*250/1000 + π/2) = cos(π/2 + π/2) = cos(π) = -1
    EXPECT_NEAR(osc.field_z(250), -1.0, 1e-12);
}

TEST(FixOscillatingEfield, LaunchPreparesRealUnitAmplitudeButExposesInputField)
{
    auto f = two_ions();
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::md::FixOscillatingEfield osc(.03, 0., 0., 100., 1.);
    osc.build({ctx, f});
    osc.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(osc.last_Ex(), .03);
    EXPECT_NEAR(f.span(kAtom_fx)[0], .6918164349185708, 1e-14);
    EXPECT_NEAR(osc.last_energy(), 1.3836328698371416, 1e-14);
    osc.set_field(.06, 0., 0.);
    osc.launch({ctx, f, 0, 50});
    EXPECT_NEAR(osc.last_Ex(), -.06, 1e-14);
    EXPECT_NEAR(osc.last_energy(), -2.767265739674283, 1e-13);
}

TEST(FixOscillatingEfield, SetTimestepReplacesConstructorTimestep)
{
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::FixOscillatingEfield(1, 2, 3, 10, dt); }, md::Phase::post_force);
}

TEST(FixOscillatingEfield, LaunchAdvancesOnlyAfterDrift)
{
    auto f = two_ions();
    cpu::Context ctx;
    cpu::md::FixOscillatingEfield osc(1., -2., 3., 4., 1., M_PI / 6);
    for (auto phase : {md::Phase::force, md::Phase::post_force})
    {
        ctx.exec.initializing_forces = true;
        osc.launch({ctx, f, slot_of(phase), 0});
        EXPECT_NEAR(osc.last_Ex(), std::sqrt(3.) / 2, 1e-15);
        ctx.exec.initializing_forces = false;
        osc.launch({ctx, f, slot_of(phase), 0});
        EXPECT_NEAR(osc.last_Ex(), -.5, 1e-15);
        EXPECT_NEAR(osc.last_Ey(), 1., 1e-15);
        EXPECT_NEAR(osc.last_Ez(), -1.5, 1e-15);
    }
}

TEST(FixOscillatingEfield, LaunchUnwrapsSignedImagesWithoutWritingForces)
{
    auto f = two_ions();
    f.span(kAtom_image)(0, 0) = -1;
    f.span(kAtom_image)(1, 1) = 2;
    f.span(kAtom_image)(0, 2) = 1;
    cpu::Context ctx;
    cpu::md::FixOscillatingEfield osc(1., -2., 3., 4., 1.);
    osc.launch({ctx, f, 0, 0, false});
    EXPECT_DOUBLE_EQ(osc.last_energy(), 22. - 80. - 60.);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 2; ++i)
            EXPECT_DOUBLE_EQ(f.span(key)[i], 0.);
    }
}

TEST(FixOscillatingEfield, SettersRejectInvalidSchedule)
{
    cpu::md::FixOscillatingEfield osc(1., 2., 3., 4., 1.);
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(osc.set_field(bad, 0., 0.), std::invalid_argument);
        EXPECT_THROW(osc.set_field(0., bad, 0.), std::invalid_argument);
        EXPECT_THROW(osc.set_field(0., 0., bad), std::invalid_argument);
        EXPECT_THROW(osc.set_waveform(bad, 0.), std::invalid_argument);
        EXPECT_THROW(osc.set_waveform(4., bad), std::invalid_argument);
        EXPECT_THROW(osc.set_timestep(bad), std::invalid_argument);
        EXPECT_THROW(cpu::md::FixOscillatingEfield(1., 2., 3., bad, 1.), std::invalid_argument);
    }
    EXPECT_THROW(osc.set_waveform(0., 0.), std::invalid_argument);
    EXPECT_THROW(osc.set_timestep(0.), std::invalid_argument);
    EXPECT_EQ(osc.period(), 4.);
}

TEST(FixOscillatingEfield, LaunchRejectsTiltedCell)
{
    auto f = two_ions();
    auto cell = f.box.cell();
    cell(0, 1) = 1.;
    f.box.set_cell(cell);
    cpu::Context ctx;
    cpu::md::FixOscillatingEfield osc(1., 0., 0., 4., 1.);
    EXPECT_THROW(osc.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(FixOscillatingEfield, ForceRevisionTracksAmplitudeAndClockEdits)
{
    cpu::md::FixOscillatingEfield osc(1., 2., 3., 4., 1., .37);
    atv_test::check_force_revision(osc, {1, 2, 3}, [](auto& f, double x, double y, double z) { f.set_field(x, y, z); });
    auto previous = osc.force_revision();
    auto check = [&] {
        const auto current = osc.force_revision();
        EXPECT_NE(previous, current);
        EXPECT_EQ(current, osc.force_revision());
        previous = current;
    };
    osc.set_waveform(8., .37);
    check();
    osc.set_waveform(8., -.37);
    check();
    osc.set_timestep(.5);
    check();
    osc.set_field(1., 2., 3.);
    osc.set_waveform(4., -.37);
    check();
}
