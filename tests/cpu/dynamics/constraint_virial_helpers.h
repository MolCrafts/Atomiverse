/// @file tests/cpu/dynamics/constraint_virial_helpers.h
/// @brief Shared constraint-virial checks of the distance-constraint solvers
///        `FixShake`, `FixRattle` and `FixLincs` on a two-atom rigid rotor.
///
/// Each solver calls these from its own test file (`test_fix_shake.cpp`,
/// `test_fix_rattle.cpp`, `test_fix_lincs.cpp`).
#pragma once

#include <cmath>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

namespace atv_test::dynamics {

/// Two atoms (masses 1 and 3) one unit apart along (1, 2, 2)/3, rotating
/// about their centre of mass; bond 0-1 of type 0.
inline ATV::cpu::Frame rotor(double velocity_scale = 1.0) {
    using namespace ATV;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_mass)[i] = i ? 3 : 1;
    const double r[3] = {1.0 / 3, 2.0 / 3, 2.0 / 3};
    const double v[3] = {0.2 / std::sqrt(5.0), -0.1 / std::sqrt(5.0), 0};
    const ColKey<StorageReal> pos[3] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<StorageReal> vel[3] = {kAtom_vx, kAtom_vy, kAtom_vz};
    for (int d = 0; d < 3; ++d) {
        f.span(pos[d])[0] = 5 + 0.75 * r[d];
        f.span(pos[d])[1] = 5 - 0.25 * r[d];
        f.span(vel[d])[0] = 0.75 * v[d] * velocity_scale;
        f.span(vel[d])[1] = -0.25 * v[d] * velocity_scale;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    f.add_bond(0, 1, 0);
    return f;
}

/// @brief `initialize_forces()` at run zero writes the analytic rigid-rotor
///        reaction virial in unit style `style`.
template <class Constraint>
void expect_initial_reaction_virial(const char* style) {
    using namespace ATV;
    cpu::Context ctx;
    ctx.units = units::from_style(style);
    auto f = rotor(1 / std::sqrt(ctx.units.kinetic_energy.scale()));
    const double dt = 0.01 * std::sqrt(ctx.units.kinetic_energy.scale());
    Constraint fix(dt, 1e-13);
    fix.constrain_bond(0, 1);
    fix.build({ctx, f});
    fix.initialize_forces({ctx, f, slot_of(md::Phase::post_force), 0});
    // Analytic rigid rotor reaction tensor. Its trace cancels the internal
    // kinetic pressure; the bond direction fixes all six components.
    double lambda = -0.75 * 0.01;
    if constexpr (std::is_same_v<Constraint, cpu::md::FixShake>) {
        // SHAKE's bootstrap force predicts one full drift with dt^2/2.
        const double v2 = 0.01 / ctx.units.kinetic_energy.scale();
        lambda = -2 * 0.75 * v2 / (1 + std::sqrt(1 - dt * dt * v2))
                 / ctx.units.velocity_impulse.scale();
    }
    const double r[3] = {1.0 / 3, 2.0 / 3, 2.0 / 3};
    const double expected[6] = {r[0] * r[0], r[1] * r[1], r[2] * r[2],
                                r[0] * r[1], r[0] * r[2], r[1] * r[2]};
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(f.meta.get(kStress)[d], lambda * expected[d], 1e-11)
            << style << " component " << d;
    const ColKey<AccReal> force[3] = {kAtom_fx, kAtom_fy, kAtom_fz};
    for (int d = 0; d < 3; ++d) {
        const double reaction =
            std::is_same_v<Constraint, cpu::md::FixShake> ? lambda * r[d] : 0.0;
        EXPECT_NEAR(f.span(force[d])[0], reaction, 1e-11);
        EXPECT_NEAR(f.span(force[d])[1], -reaction, 1e-11);
    }
}

/// @brief One velocity-Verlet step of the rotor with the constraint mounted:
///        the bond length is held and the constraint virial cancels the
///        kinetic pressure (molecular pressure zero).
template <class Constraint>
void expect_rigid_rotor_molecular_pressure() {
    using namespace ATV;
    auto f = rotor();
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_evaluator(cpu::BondHarmonic{{0.0}, {1.0}});
    sim.set_integrator(cpu::md::VelocityVerlet{0.002});
    Constraint fix(0.002, 1e-13);
    fix.constrain_bond(0, 1);
    sim.set_observer(std::move(fix));
    sim.build();
    sim.run(f, 1);
    double dx = f.span(kAtom_x)[0] - f.span(kAtom_x)[1];
    double dy = f.span(kAtom_y)[0] - f.span(kAtom_y)[1];
    double dz = f.span(kAtom_z)[0] - f.span(kAtom_z)[1];
    EXPECT_NEAR(dx * dx + dy * dy + dz * dz, 1, 2e-10);
    const auto& w = f.meta.get(kStress);
    EXPECT_NEAR(w[0] + w[1] + w[2] + 2 * f.meta.get(kKinetic), 0, 3e-7);
}

} // namespace atv_test::dynamics
