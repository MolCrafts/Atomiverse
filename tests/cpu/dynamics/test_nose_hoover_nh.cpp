/// @file tests/cpu/dynamics/test_nose_hoover_nh.cpp
/// @brief Unit tests of `cpu::md::NoseHooverNH` (cpu/dynamics/nose_hoover_nh.h):
///        one MTK initial propagation against its analytical zero-force
///        limit (Martyna et al., JCP 101, 4177 (1994),
///        doi:10.1063/1.467468), and the live degree-of-freedom count.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/dof.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

#include "cpu/dynamics/thermostat_dof_helpers.h"

TEST(NoseHooverNH, LaunchMtkUsesAtomCountIndependentlyOfConstraintDof)
{
    for (int constraints : {0, 1, 2})
    {
        ATV::cpu::Frame frame(2);
        frame.box = ATV::cpu::Box::cubic(10);
        constexpr double kinetic = 2;
        constexpr double dt = 0.2;
        const double speed = std::sqrt(kinetic / ATV::units::UnitSystem::lj().kinetic_energy.scale());
        frame.span(ATV::kAtom_mass)[0] = frame.span(ATV::kAtom_mass)[1] = 1;
        frame.span(ATV::kAtom_vy)[0] = speed;
        frame.span(ATV::kAtom_vy)[1] = -speed;
        frame.meta.get(ATV::kKinetic) = kinetic;
        ATV::cpu::Context context;
        ATV::cpu::publish_global_dof(context, frame, constraints);
        const double dof = context.md.n_dof_global;
        const double kT = 2 * kinetic / dof;
        ATV::cpu::md::NoseHooverNH npt(kT / ATV::units::UnitSystem::lj().boltzmann_constant(), 1, 0, 1, dt, 0, 1, 1);
        npt.build({context, frame});
        npt.initialize_forces({context, frame, ATV::slot_of(ATV::md::Phase::end_of_step), 0});
        const double before = frame.box.volume();
        npt.launch({context, frame, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
        // At P=0 with initial chain momenta zero and T measured exactly,
        // eps_dot = KE*(1+1/N)*dt/W and ln(V'/V) = 3*eps_dot*dt.
        const double W = 3 * (frame.nlocal() + 1) * kT;
        const double expected = 3 * kinetic * (1 + 1.0 / 2) * dt * dt / W;
        EXPECT_NEAR(std::log(frame.box.volume() / before), expected, 1e-13) << "constraints=" << constraints;
        const double half_dilation = std::exp(expected / 6);
        const double updated_vy = frame.span(ATV::kAtom_vy)[0];
        EXPECT_NEAR(frame.span(ATV::kAtom_y)[0], updated_vy * dt * half_dilation, 1e-13)
            << "constraints=" << constraints;
        npt.destroy({context, frame});
    }
}

TEST(NoseHooverNH, LaunchWithoutBarostatAxisDriftsAtFixedCellRevision)
{
    ATV::cpu::Frame frame(2);
    frame.box = ATV::cpu::Box::cubic(10);
    frame.span(ATV::kAtom_mass)[0] = frame.span(ATV::kAtom_mass)[1] = 1;
    frame.span(ATV::kAtom_vx)[0] = 1;
    frame.span(ATV::kAtom_vx)[1] = -1;
    ATV::cpu::Context context;
    ATV::cpu::publish_global_dof(context, frame, 0);
    constexpr double dt = 0.01;
    // tau_P > 0 but no coupled axis: LAMMPS pstat_flag = 0.
    ATV::cpu::md::NoseHooverNH nvt(1, 1, 0, 1, dt, 0, 1, 1, {false, false, false});
    EXPECT_FALSE(nvt.requires_system_stress());
    nvt.build({context, frame});
    const auto revision = frame.box.revision();
    nvt.launch({context, frame, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
    EXPECT_EQ(frame.box.revision(), revision);
    EXPECT_GT(frame.span(ATV::kAtom_x)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_x)[0], frame.span(ATV::kAtom_vx)[0] * dt);
    nvt.destroy({context, frame});
}

TEST(NoseHooverNH, LaunchUsesUpdatedConstraintDofWithoutRebuilding)
{
    atv_test::dynamics::expect_launch_uses_live_dof_count(ATV::cpu::md::NoseHooverNH{300.0, 100.0, 0.0, 1000.0, 1.0},
                                                          ATV::cpu::md::NoseHooverNH{300.0, 100.0, 0.0, 1000.0, 1.0},
                                                          ATV::md::Phase::initial_integrate);
    atv_test::dynamics::expect_launch_uses_live_dof_count(ATV::cpu::md::NoseHooverNH{300.0, 0, 0, 1000.0, 1.0},
                                                          ATV::cpu::md::NoseHooverNH{300.0, 0, 0, 1000.0, 1.0},
                                                          ATV::md::Phase::initial_integrate);
}

TEST(NoseHooverNH, RequiresSystemStressIsTrue)
{
    ATV::cpu::md::NoseHooverNH npt{300.0, 100.0, 0.0, 1000.0, 1.0};
    EXPECT_TRUE(npt.requires_system_stress());
}

TEST(NoseHooverNH, LaunchScalesXyTiltWithYBarostat)
{
    using namespace ATV;
    cpu::Frame f(2);
    Mat3 cell = Mat3::cubic(10.0);
    cell(0, 1) = 2.0;
    f.box.set_cell(cell);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = 5.0;
        f.span(kAtom_y)[i] = 3.0;
        f.span(kAtom_vy)[i] = i ? -1.0 : 1.0;
    }
    cpu::Context ctx;
    cpu::publish_global_dof(ctx, f, 0);
    constexpr double dt = 0.1;
    constexpr double kT = 2.0 / 3.0;
    cpu::md::NoseHooverNH npt{kT, 1, 0, 1, dt, 0, 1, 0, {false, true, false}};
    npt.build({ctx, f});
    npt.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    // V Py = 2 KE_y = 2, MTK adds 2 KE_y / N = 1. LAMMPS scales
    // both xy and Ly by exp(omega_y * dt), preserving their ratio.
    const double half = std::exp(0.5 * dt * (0.5 * dt * 3 / (3 * kT)));
    EXPECT_NEAR(f.box.cell()(0, 1), 2 * half * half, 1e-14);
    EXPECT_NEAR(f.box.cell()(1, 1), 10 * half * half, 1e-14);
    const double drift = dt * f.span(kAtom_vy)[0];
    EXPECT_NEAR(f.span(kAtom_x)[0], 5 + 0.2 * (3 * (half * half - 1) + drift * (half - 1)), 1e-14);
    EXPECT_NEAR(f.span(kAtom_y)[0], (3 * half + drift) * half, 1e-14);
}

namespace
{

/// Two atoms moving apart along y with total kinetic energy `kinetic`
/// (units lj), the global DOF published on `context`.
ATV::cpu::Frame moving_pair(ATV::cpu::Context& context, double kinetic)
{
    ATV::cpu::Frame frame(2);
    frame.box = ATV::cpu::Box::cubic(10);
    const double speed = std::sqrt(kinetic / ATV::units::UnitSystem::lj().kinetic_energy.scale());
    frame.span(ATV::kAtom_mass)[0] = frame.span(ATV::kAtom_mass)[1] = 1;
    frame.span(ATV::kAtom_vy)[0] = speed;
    frame.span(ATV::kAtom_vy)[1] = -speed;
    frame.meta.get(ATV::kKinetic) = kinetic;
    ATV::cpu::publish_global_dof(context, frame, 0);
    return frame;
}

} // namespace

TEST(NoseHooverNH, BuildTakesItsReferenceTemperatureFromTheStartAndKeepsIt)
{
    // LAMMPS fix nph: FixNH::setup sets t0 from the current temperature
    // once; the barostat masses use it and a later run keeps it.
    ATV::cpu::Context context;
    constexpr double kinetic = 2;
    constexpr double dt = 0.2;
    ATV::cpu::Frame frame = moving_pair(context, kinetic);
    const double T0 = 2 * kinetic / (context.md.n_dof_global * ATV::units::UnitSystem::lj().boltzmann_constant());
    ATV::cpu::md::NoseHooverNH nph(0, 0, 0, 1, dt, 0, 1, 1);
    EXPECT_FALSE(nph.thermostat());
    nph.build({context, frame});
    EXPECT_DOUBLE_EQ(nph.reference_temperature(), T0);

    // The same first step as fix npt at T = T0 (the atom chain of fix npt
    // does nothing when the temperature sits exactly at its setpoint).
    ATV::cpu::Frame twin = moving_pair(context, kinetic);
    ATV::cpu::md::NoseHooverNH npt(T0, 1, 0, 1, dt, 0, 1, 1);
    npt.build({context, twin});
    const int first = ATV::slot_of(ATV::md::Phase::initial_integrate);
    nph.launch({context, frame, first, 0});
    npt.launch({context, twin, first, 0});
    EXPECT_NEAR(frame.box.volume(), twin.box.volume(), 1e-12);
    nph.destroy({context, frame});

    frame.span(ATV::kAtom_vy)[0] *= 2;
    frame.span(ATV::kAtom_vy)[1] *= 2;
    nph.build({context, frame});
    EXPECT_DOUBLE_EQ(nph.reference_temperature(), T0);
    nph.destroy({context, frame});
    npt.destroy({context, twin});
}

TEST(NoseHooverNH, BuildUsesNphTargetTemperatureIsPtemp)
{
    ATV::cpu::Context context;
    ATV::cpu::Frame frame = moving_pair(context, 2);
    ATV::cpu::md::NoseHooverNH nph(1.5, 0, 0, 1, 0.2);
    nph.build({context, frame});
    EXPECT_DOUBLE_EQ(nph.reference_temperature(), 1.5);
    nph.destroy({context, frame});
}

TEST(NoseHooverNH, BuildDoesNotKeepARejectedReferenceTemperature)
{
    ATV::cpu::Context context;
    auto cold = moving_pair(context, 1e-8);
    ATV::cpu::md::NoseHooverNH nph(0, 0, 0, 1, 0.2);
    EXPECT_THROW(nph.build({context, cold}), std::runtime_error);
    auto warm = moving_pair(context, 1.5);
    nph.build({context, warm});
    EXPECT_NEAR(nph.reference_temperature(), 1.0, 1e-14);
}

TEST(NoseHooverNH, LaunchSeparatesLivePressureFromSetupKineticEnergy)
{
    // Isotropic MTK, zero virial and target pressure. The measured setup
    // K = 2 differs from the mass reference (3/2) T0 = 2.25. An external
    // rescale before the first kick changes only the pressure term.
    using namespace ATV;
    for (double scale : {1.0, 2.0})
    {
        cpu::Context context;
        auto frame = moving_pair(context, 2);
        constexpr double dt = 0.2;
        cpu::md::NoseHooverNH nph(1.5, 0, 0, 1, dt, 0, 3, 0);
        nph.build({context, frame});
        nph.initialize_forces({context, frame, slot_of(md::Phase::end_of_step), 0});
        frame.span(kAtom_vy)[0] *= scale;
        frame.span(kAtom_vy)[1] *= scale;
        const double volume = frame.box.volume();
        nph.launch({context, frame, slot_of(md::Phase::initial_integrate), 0});
        // W = (N+1) T0 tau_P^2, log(V'/V) = dt² (Klive + Ksetup/N) / W.
        EXPECT_NEAR(std::log(frame.box.volume() / volume), dt * dt * (2 * scale * scale + 1) / 4.5, 1e-13);
    }
}

TEST(NoseHooverNH, ConstructorRejectsRampsColdStartsAndNegativeDamping)
{
    using ATV::cpu::md::NoseHooverNH;
    EXPECT_THROW(NoseHooverNH(1, -1, 0, 1, 0.2), std::invalid_argument);
    EXPECT_THROW(NoseHooverNH(1, 0, 0, 1, 0.2, 0, 3, 3, {true, true, true}, 2), std::invalid_argument);
    EXPECT_THROW(NoseHooverNH(1, 1, 0, -1, 0.2), std::invalid_argument);
    // tau_T = tau_P = 0 is fix nve.
    EXPECT_THROW(NoseHooverNH(1, 0, 0, 0, 0.2), std::invalid_argument);
    ATV::cpu::Context context;
    ATV::cpu::Frame frame = moving_pair(context, 0);
    NoseHooverNH nph(0, 0, 0, 1, 0.2);
    EXPECT_THROW(nph.build({context, frame}), std::runtime_error);
}

TEST(NoseHooverNH, ConstructorWithZeroPressureDampingIsFixNhWithoutTheBarostat)
{
    // LAMMPS fix nvt: FixNH with pstat_flag = 0 reads no virial.
    ATV::cpu::md::NoseHooverNH nvt(1, 1, 0, 0, 0.2);
    EXPECT_TRUE(nvt.thermostat());
    EXPECT_FALSE(nvt.barostat());
    EXPECT_FALSE(nvt.requires_system_stress());
    ATV::cpu::md::NoseHooverNH npt(1, 1, 0, 1, 0.2);
    EXPECT_TRUE(npt.barostat());
    EXPECT_TRUE(npt.requires_system_stress());
}

TEST(NoseHooverNH, LaunchConstrainsScaledDriftAcrossPeriodicFace)
{
    using namespace ATV;
    constexpr double dt = 0.1;
    for (double tau_p : {0.0, 1.0})
    {
        SCOPED_TRACE(tau_p);
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(10);
        frame.span(kAtom_mass)[0] = frame.span(kAtom_mass)[1] = 1;
        frame.span(kAtom_y)[0] = 9.5;
        frame.span(kAtom_y)[1] = 0.5;
        // Tangential motion requires a radial impulse even in NVT.
        frame.span(kAtom_vx)[0] = 0.5;
        frame.span(kAtom_vx)[1] = -0.5;
        frame.clear_tag_index();
        frame.rebuild_tag_index(0, 2);
        frame.add_bond(0, 1, 0);
        cpu::Context ctx;
        ctx.units = units::from_style("lj");
        cpu::publish_global_dof(ctx, frame, 1);
        cpu::md::FixShake shake(dt);
        shake.constrain_bond(0, 1);
        cpu::md::NoseHooverNH nh{1, 1, 0, tau_p, dt};
        shake.build({ctx, frame});
        nh.build({ctx, frame});
        const auto phase = slot_of(md::Phase::initial_integrate);
        shake.launch({ctx, frame, phase, 1});
        nh.launch({ctx, frame, phase, 1});
        const double dx = frame.span(kAtom_x)[1] - frame.span(kAtom_x)[0];
        const double dy = frame.span(kAtom_y)[1] - frame.span(kAtom_y)[0] + frame.box.length(1);
        EXPECT_NEAR(dx * dx + dy * dy, 1, shake.default_tolerance());
        shake.destroy({ctx, frame});
        EXPECT_EQ(ctx.md.shake, nullptr);
    }
}

namespace
{

/// Largest change of `kConserved` over two time units of an ideal gas (no
/// forces, so the virial stays zero) under fix npt with a barostat chain.
double conserved_drift(double dt, std::array<bool, 3> axes)
{
    ATV::cpu::Context context;
    ATV::cpu::Frame frame = moving_pair(context, 2);
    ATV::cpu::md::NoseHooverNH npt(1, 1, 0.01, 1, dt, 0, 3, 3, axes);
    npt.build({context, frame});
    double first = 0;
    double drift = 0;
    const int steps = static_cast<int>(std::lround(2 / dt));
    for (int step = 0; step < steps; ++step)
    {
        for (auto phase :
             {ATV::md::Phase::initial_integrate, ATV::md::Phase::final_integrate, ATV::md::Phase::end_of_step})
            npt.launch({context, frame, ATV::slot_of(phase), step});
        const double now = frame.meta.get(ATV::kConserved);
        if (step == 0)
            first = now;
        drift = std::max(drift, std::abs(now - first));
    }
    npt.destroy({context, frame});
    return drift;
}

} // namespace

TEST(NoseHooverNH, LaunchConservesTheExtendedEnergyToSecondOrder)
{
    for (const std::array<bool, 3> axes :
         {std::array{true, true, true}, std::array{true, true, false}, std::array{false, true, false}})
    {
        SCOPED_TRACE(axes[0] + axes[1] + axes[2]);
        const double coarse = conserved_drift(0.02, axes);
        EXPECT_LT(coarse, 1e-2);
        EXPECT_NEAR(coarse / conserved_drift(0.01, axes), 4, 0.2);
    }
}

TEST(NoseHooverNH, BuildRejectsZeroMass)
{
    ATV::cpu::Context context;
    ATV::cpu::Frame frame = moving_pair(context, 2);
    frame.span(ATV::kAtom_mass)[1] = 0;
    // A declared site does not help: every row is divided by its mass.
    context.md.n_massless_sites = 1;
    ATV::cpu::md::NoseHooverNH npt(1, 1, 0, 1, 0.2);
    EXPECT_THROW(npt.build({context, frame}), std::invalid_argument);
}

TEST(NoseHooverNH, SettersRejectOutOfRangeValues)
{
    ATV::cpu::md::NoseHooverNH npt(300, 100, 0, 1000, 1);
    EXPECT_THROW(npt.set_surface_tension(std::nan(""), 2), std::invalid_argument);
    EXPECT_THROW(npt.set_surface_tension(0.1, 0), std::invalid_argument);
    EXPECT_THROW(npt.set_run_span(10, 9), std::invalid_argument);
    EXPECT_THROW(ATV::cpu::md::NoseHooverNH(300, 100, 0, 1000, 1, 0, 3, 3, {true, true, true}, -1),
                 std::invalid_argument);
}
