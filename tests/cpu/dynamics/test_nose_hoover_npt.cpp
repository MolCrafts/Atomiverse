/// @file tests/cpu/dynamics/test_nose_hoover_npt.cpp
/// @brief Unit tests of `cpu::md::NoseHooverNPT` (cpu/dynamics/nose_hoover_npt.h):
///        one MTK initial propagation against its analytical zero-force
///        limit (Martyna et al., JCP 101, 4177 (1994),
///        doi:10.1063/1.467468), and the live degree-of-freedom count.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/dof.h"
#include "atomiverse/cpu/dynamics/nose_hoover_npt.h"
#include <cmath>
#include <gtest/gtest.h>

#include "cpu/dynamics/thermostat_dof_helpers.h"

TEST(NoseHooverNPT, LaunchMtkUsesAtomCountIndependentlyOfConstraintDof) {
    for (int constraints : {0, 1, 2}) {
        ATV::cpu::Frame frame(2);
        frame.box = ATV::cpu::Box::cubic(10);
        constexpr double kinetic = 2, dt = 0.2;
        const double speed = std::sqrt(
            kinetic / ATV::units::UnitSystem::lj().kinetic_energy.scale());
        frame.span(ATV::kAtom_mass)[0] = frame.span(ATV::kAtom_mass)[1] = 1;
        frame.span(ATV::kAtom_vy)[0] = speed;
        frame.span(ATV::kAtom_vy)[1] = -speed;
        frame.meta.get(ATV::kKinetic) = kinetic;
        ATV::cpu::Context context;
        ATV::cpu::publish_global_dof(context, frame, constraints);
        const double dof = context.md.n_dof_global;
        const double kT = 2 * kinetic / dof;
        ATV::cpu::md::NoseHooverNPT npt(
            kT / ATV::units::UnitSystem::lj().boltzmann_constant(), 1, 0, 1, dt,
            0, 1, 1);
        npt.build({context, frame});
        npt.initialize_forces(
            {context, frame, ATV::slot_of(ATV::md::Phase::end_of_step), 0});
        const double before = frame.box.volume();
        npt.launch({context, frame,
                    ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
        // At P=0 with initial chain momenta zero and T measured exactly,
        // eps_dot = KE*(1+1/N)*dt/W and ln(V'/V) = 3*eps_dot*dt.
        const double W = 3 * (frame.nlocal() + 1) * kT;
        const double expected = 3 * kinetic * (1 + 1.0 / 2) * dt * dt / W;
        EXPECT_NEAR(std::log(frame.box.volume() / before), expected, 1e-13)
            << "constraints=" << constraints;
        const double half_dilation = std::exp(expected / 6);
        const double updated_vy = frame.span(ATV::kAtom_vy)[0];
        EXPECT_NEAR(frame.span(ATV::kAtom_y)[0],
                    updated_vy * dt * half_dilation, 1e-13)
            << "constraints=" << constraints;
        npt.destroy({context, frame});
    }
}

TEST(NoseHooverNPT, LaunchUsesUpdatedConstraintDofWithoutRebuilding) {
    atv_test::dynamics::expect_launch_uses_live_dof_count(
        ATV::cpu::md::NoseHooverNPT{300.0, 100.0, 0.0, 1000.0, 1.0},
        ATV::cpu::md::NoseHooverNPT{300.0, 100.0, 0.0, 1000.0, 1.0},
        ATV::md::Phase::initial_integrate);
}

TEST(NoseHooverNPT, RequiresSystemStressIsTrue) {
    ATV::cpu::md::NoseHooverNPT npt{300.0, 100.0, 0.0, 1000.0, 1.0};
    EXPECT_TRUE(npt.requires_system_stress());
}

TEST(NoseHooverNPT, LaunchScalesXyTiltWithYBarostat) {
    using namespace ATV;
    cpu::Frame f(2);
    Mat3 cell = Mat3::cubic(10.0);
    cell(0, 1) = 2.0;
    f.box.set_cell(cell);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = 5.0;
        f.span(kAtom_y)[i] = 3.0;
        f.span(kAtom_vy)[i] = i ? -1.0 : 1.0;
    }
    cpu::Context ctx;
    cpu::publish_global_dof(ctx, f, 0);
    constexpr double dt = 0.1, kT = 2.0 / 3.0;
    cpu::md::NoseHooverNPT npt{kT, 1, 0, 1, dt, 0, 1, 0, {false, true, false}};
    npt.build({ctx, f});
    npt.launch({ctx, f, slot_of(md::Phase::initial_integrate), 0});
    // V Py = 2 KE_y = 2, MTK adds 2 KE_y / N = 1. LAMMPS scales
    // both xy and Ly by exp(omega_y * dt), preserving their ratio.
    const double half = std::exp(0.5 * dt * (0.5 * dt * 3 / (3 * kT)));
    EXPECT_NEAR(f.box.cell()(0, 1), 2 * half * half, 1e-14);
    EXPECT_NEAR(f.box.cell()(1, 1), 10 * half * half, 1e-14);
    const double drift = dt * f.span(kAtom_vy)[0];
    EXPECT_NEAR(f.span(kAtom_x)[0],
                5 + 0.2 * (3 * (half * half - 1) + drift * (half - 1)), 1e-14);
    EXPECT_NEAR(f.span(kAtom_y)[0], (3 * half + drift) * half, 1e-14);
}
