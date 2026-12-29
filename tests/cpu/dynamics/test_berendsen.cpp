/// @file tests/cpu/dynamics/test_berendsen.cpp
/// @brief Unit tests of `cpu::md::Berendsen` (cpu/dynamics/berendsen.h):
///        constructor checks, `set_timestep()` and the velocity rescale of
///        one `launch()`.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/init.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/thermostat_dof_helpers.h"
#include "cpu/dynamics/timestep_helpers.h"

using namespace ATV;

using atv_test::dynamics::make_ctx;
using atv_test::dynamics::two_movers;

namespace
{

/// Instantaneous temperature (lj units) of `f` over `n_dof` degrees of freedom.
double temperature(const cpu::Frame& f, int n_dof)
{
    double ke = 0;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        const double vx = f.span(kAtom_vx)[i];
        ke += f.span(kAtom_mass)[i] * vx * vx;
    }
    ke *= 0.5 * units::UnitSystem::lj().kinetic_energy.scale();
    return 2.0 * ke / (n_dof * units::UnitSystem::lj().boltzmann_constant());
}

} // namespace

TEST(Berendsen, LaunchScalesVelocitiesByBerendsenFactor)
{
    // lj units (mvv2e = boltz = 1): T_before = 1/3, T₀ = 0.5, so
    // λ ≈ 1.0025.
    constexpr double mass = 1.0;
    constexpr double v = 1.0;
    constexpr double dt = 1.0;
    constexpr double tau = 100.0;
    constexpr double T0 = 0.5;
    constexpr int n_dof = 6;

    cpu::Frame f = two_movers(mass, v);
    const double T_before = temperature(f, n_dof);

    cpu::md::Berendsen th(T0, tau, dt);
    cpu::Context ctx = make_ctx(n_dof);
    cpu::md::KineticEnergy{}.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
    th.build({ctx, f});
    th.launch({ctx, f, ATV::slot_of(md::Phase::end_of_step), 0});

    // λ = sqrt(1 + (dt/τ)(T₀/T − 1)) — Berendsen 1984 Eq. 11.
    const double lambda = std::sqrt(1.0 + (dt / tau) * (T0 / T_before - 1.0));
    EXPECT_NEAR(f.span(kAtom_vx)[0], v * lambda, 1e-12);
    EXPECT_NEAR(f.span(kAtom_vx)[1], v * lambda, 1e-12);
    EXPECT_EQ(f.span(kAtom_vy)[0], 0.0);
}

TEST(Berendsen, LaunchMovesTemperatureTowardSetpointFromBothSides)
{
    constexpr double dt = 1.0;
    constexpr double tau = 50.0;
    constexpr double T0 = 0.5; // lj units
    constexpr int n_dof = 6;

    // Hot start cools (T = 4/3), cold start warms (T = 1/12).
    for (double v : {2.0, 0.5})
    {
        cpu::Frame f = two_movers(1.0, v);
        const double T_before = temperature(f, n_dof);
        cpu::md::Berendsen th(T0, tau, dt);
        cpu::Context ctx = make_ctx(n_dof);
        cpu::md::KineticEnergy{}.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
        th.build({ctx, f});
        th.launch({ctx, f, ATV::slot_of(md::Phase::end_of_step), 0});
        const double T_after = temperature(f, n_dof);
        EXPECT_LT(std::fabs(T_after - T0), std::fabs(T_before - T0));
    }
}

TEST(Berendsen, LaunchUsesUpdatedConstraintDofWithoutRebuilding)
{
    // lj units: T = 0.4 over 5 dof, T₀ = 0.5.
    auto frame = two_movers(1.0, 1.0);
    auto ctx = make_ctx(6);
    cpu::md::Berendsen thermostat(0.5, 100.0, 1.0);
    cpu::md::KineticEnergy{}.launch({ctx, frame, slot_of(md::Phase::end_of_step), 0});
    thermostat.build({ctx, frame});
    ctx.md.n_dof_global = 5;
    const double before = temperature(frame, 5);
    const double expected = 1.0 * std::sqrt(1.0 + 0.01 * (0.5 / before - 1.0));
    thermostat.launch({ctx, frame, ATV::slot_of(md::Phase::end_of_step), 0});
    EXPECT_NEAR(frame.span(kAtom_vx)[0], expected, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_vx)[1], expected, 1e-14);
}

TEST(Berendsen, LaunchRejectsZeroTemperatureBeforeScaling)
{
    constexpr int n_dof = 6;
    cpu::Frame f = two_movers(1.0, 0.0);
    cpu::md::Berendsen th(300.0, 50.0, 1.0);
    cpu::Context ctx = make_ctx(n_dof);
    cpu::md::KineticEnergy{}.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
    th.build({ctx, f});
    EXPECT_THROW(th.launch({ctx, f, ATV::slot_of(md::Phase::end_of_step), 0}), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_vx)[0], 0.0);
    EXPECT_TRUE(std::isfinite(f.span(kAtom_vx)[0]));
}

TEST(Berendsen, ConstructorRejectsNonPositiveArguments)
{
    EXPECT_THROW(cpu::md::Berendsen(0.0, 50.0, 1.0), std::invalid_argument);
    EXPECT_THROW(cpu::md::Berendsen(300.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(cpu::md::Berendsen(300.0, 50.0, 0.0), std::invalid_argument);
}

TEST(Berendsen, SetTimestepReplacesConstructorTimestep)
{
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::Berendsen(0.005, 100, dt); }, md::Phase::end_of_step);
}

TEST(Berendsen, SetRampRejectsInvalidStopOrSpan)
{
    cpu::md::Berendsen th(100.0, 50.0, 1.0);
    EXPECT_THROW(th.set_ramp(0.0, 0, 10), std::invalid_argument);
    EXPECT_THROW(th.set_ramp(std::numeric_limits<double>::quiet_NaN(), 0, 10), std::invalid_argument);
    EXPECT_THROW(th.set_ramp(500.0, 10, 10), std::invalid_argument);
}

TEST(Berendsen, LaunchInterpolatesRampedSetpointOverRunSpan)
{
    cpu::md::Berendsen th(100.0, 50.0, 1.0);
    th.set_ramp(500.0, 0, 10);
    cpu::Frame f = two_movers(1.0, 0.02);
    cpu::Context ctx = make_ctx(6);
    cpu::md::KineticEnergy{}.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
    th.build({ctx, f});
    th.launch({ctx, f, ATV::slot_of(md::Phase::end_of_step), 4});
    EXPECT_NEAR(th.T_target(), 300.0, 1e-12); // halfway
}
