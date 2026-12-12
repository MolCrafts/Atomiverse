/// @file tests/mpi/dynamics/cross_rank_virial_helpers.h
/// @brief Shared multi-rank constraint-virial checks of the distance-constraint
///        solvers `FixShake` and `FixRattle`: six rigid unit dimers, three of
///        them straddling the x = 12 mid-plane of a 24-unit box, so under a
///        spatial decomposition a constrained pair spans two ranks.
///
/// Each solver calls these from its own test file (`test_fix_shake.cpp`,
/// `test_fix_rattle.cpp`). Serial rigid-rotor virial checks live in
/// tests/cpu/dynamics/constraint_virial_helpers.h.
#pragma once

#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

namespace atv_test::dynamics {

/// Six unit-length dimers along x, y and z (two per axis), rotating with
/// tangential velocity 0.1; bonds 2c+1 - 2c+2 of type 0 (zero-force spring).
inline ATV::cpu::Frame straddling_dimers() {
    using namespace ATV;
    cpu::Frame f(12);
    f.box = cpu::Box::cubic(24);
    const ColKey<StorageReal> pos[3] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<StorageReal> vel[3] = {kAtom_vx, kAtom_vy, kAtom_vz};
    for (int c = 0; c < 6; ++c) {
        const int axis = c % 3;
        for (int a = 0; a < 2; ++a) {
            int i = 2 * c + a;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_tag)[i] = i + 1;
            for (int d = 0; d < 3; ++d)
                f.span(pos[d])[i] =
                    d == axis ? 12 + (a ? 0.5 : -0.5) : (c < 3 ? 6 : 18);
            f.span(vel[(axis + 1) % 3])[i] = a ? 0.1 : -0.1;
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 12);
    for (int c = 0; c < 6; ++c)
        f.add_bond(2 * c + 1, 2 * c + 2, 0);
    return f;
}

inline double stress_trace(const ATV::cpu::Frame& f) {
    const auto& w = f.meta.get(ATV::kStress);
    return w[0] + w[1] + w[2];
}

/// Build LJ-unit MD with a zero-force harmonic bond and `Constraint` holding
/// bond type 0 rigid (dt 0.002, tolerance 1e-13), then hand the built driver
/// and the dimer frame to `check`.
template <class Constraint, class Check>
void with_constrained_dimers(Check&& check) {
    using namespace ATV;
    auto f = straddling_dimers();
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::md::NeighborList<>{2.0, 0.5});
    sim.set_evaluator(cpu::BondHarmonic{{0.0}, {1.0}});
    sim.set_integrator(cpu::md::VelocityVerlet{0.002});
    Constraint fix{0.002, 1e-13};
    fix.constrain_bond(0, 1);
    sim.set_observer(std::move(fix));
    sim.build();
    check(sim, f);
}

/// @brief Force initialization (run 0) writes the reaction virial of each
///        cross-rank pair once: trace -0.12 for six dimers.
template <class Constraint>
void expect_cross_rank_initial_virial() {
    with_constrained_dimers<Constraint>([](auto& sim, ATV::cpu::Frame& f) {
        sim.run(f, 0);
        EXPECT_NEAR(stress_trace(f), -0.12, 1e-8);
    });
}

/// @brief After one constrained step the virial trace cancels twice the
///        kinetic energy (zero molecular pressure) under decomposition.
template <class Constraint>
void expect_cross_rank_zero_molecular_pressure() {
    with_constrained_dimers<Constraint>([](auto& sim, ATV::cpu::Frame& f) {
        sim.run(f, 0);
        sim.run(f, 1);
        EXPECT_NEAR(stress_trace(f) + 2 * f.meta.get(ATV::kKinetic), 0, 1e-6);
    });
}

} // namespace atv_test::dynamics
