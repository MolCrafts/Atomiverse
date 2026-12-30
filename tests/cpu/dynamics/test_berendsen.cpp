/// @file tests/cpu/dynamics/test_berendsen.cpp
/// @brief Unit tests of `cpu::md::Berendsen` (cpu/dynamics/berendsen.h):
///        constructor checks, `set_timestep()` and the velocity rescale of
///        one `launch()`.
#include <gtest/gtest.h>

#include <array>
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

TEST(Berendsen, ConstructorRejectsNonfiniteParameters)
{
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::md::Berendsen(bad, 1, 1), std::invalid_argument);
        EXPECT_THROW(cpu::md::Berendsen(1, bad, 1), std::invalid_argument);
        EXPECT_THROW(cpu::md::Berendsen(1, 1, bad), std::invalid_argument);
        EXPECT_THROW(cpu::md::Berendsen(1, 1, 1, bad), std::invalid_argument);
    }
}

TEST(Berendsen, InitializeForcesReadsWorkFromEachFrame)
{
    auto ctx = make_ctx(2);
    cpu::md::Berendsen bath(4, 1, 1);
    for (double work : {-2., 0.})
    {
        auto f = two_movers(1, 1);
        f.meta.get(kKinetic) = 1;
        f.meta.get(kEnergy) = 3;
        f.meta.get(kThermostatEnergy) = work;
        bath.initialize_forces({ctx, f, slot_of(md::Phase::end_of_step), 0});
        EXPECT_DOUBLE_EQ(bath.thermostat_energy(), work);
        EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 4 + work);
        EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 1);
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
    }
}

TEST(Berendsen, LaunchScalesWithoutClippingAndAccumulatesSignedWork)
{
    // Eq. 11 at dt = tau, K = T = 1. The endpoint gives K' = T*, lambda = sqrt(T*).
    auto ctx = make_ctx(2);
    for (double target : {4., 0.25})
    {
        auto f = two_movers(1, 1);
        f.meta.get(kKinetic) = 1;
        // Supply all six moment entries to exercise off-diagonal scaling too.
        const std::array<double, 6> stress{1.0 / 7, 4.0 / 7, 9.0 / 7, 2.0 / 7, 3.0 / 7, 6.0 / 7};
        f.meta.get(kStressKinetic) = stress;
        f.meta.get(kThermostatEnergy) = 0.5;
        f.grow(3);
        f.set_nghost(1);
        f.span(kAtom_vx)[2] = 7;
        cpu::md::Berendsen bath(target, 1, 1);
        bath.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], std::sqrt(target));
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[2], 7);
        EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), target);
        for (std::size_t i = 0; i < stress.size(); ++i)
            EXPECT_DOUBLE_EQ(f.meta.get(kStressKinetic)[i], stress[i] * target);
        EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 1.5 - target);
        EXPECT_DOUBLE_EQ(bath.thermostat_energy(), 1.5 - target);
        EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 1.5);
    }
}

TEST(Berendsen, LaunchWithoutDegreesOfFreedomLeavesTheBathIdle)
{
    auto ctx = make_ctx(0);
    auto f = two_movers(1, 1);
    f.meta.get(kKinetic) = 1;
    cpu::md::Berendsen bath(4, 1, 1);
    bath.launch({ctx, f, slot_of(md::Phase::end_of_step), 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
    EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 0);
    EXPECT_DOUBLE_EQ(f.meta.get(kConserved), 1);
}

TEST(Berendsen, LaunchRejectsInvalidScaleBeforeChangingVelocities)
{
    auto ctx = make_ctx(2);
    auto f = two_movers(1, 1);
    f.meta.get(kKinetic) = 1;
    for (double target : {0.25, std::numeric_limits<double>::max()})
    {
        cpu::md::Berendsen bath(target, 1, 2);
        EXPECT_THROW(bath.launch({ctx, f, slot_of(md::Phase::end_of_step), 0}), std::runtime_error);
        EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 1);
        EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 1);
        EXPECT_DOUBLE_EQ(f.meta.get(kThermostatEnergy), 0);
    }
}

TEST(Berendsen, LaunchHoldsEndpointAtMaximumStep)
{
    auto ctx = make_ctx(2);
    auto f = two_movers(1, 1);
    f.meta.get(kKinetic) = 1;
    cpu::md::Berendsen bath(1, 1, 1, 4);
    EXPECT_THROW(bath.launch({ctx, f, slot_of(md::Phase::end_of_step), 0}), std::logic_error);
    EXPECT_THROW(bath.set_run_span(1, 1), std::invalid_argument);
    bath.set_run_span(0, 1);
    bath.launch({ctx, f, slot_of(md::Phase::end_of_step), std::numeric_limits<BigInt>::max()});
    EXPECT_DOUBLE_EQ(bath.T_target(), 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kKinetic), 4);
}
