/// @file tests/cpu/dynamics/test_nose_hoover.cpp
/// @brief Unit tests of `cpu::md::NoseHoover` (cpu/dynamics/nose_hoover.h):
///        constructor and `set_T_target()` checks, `set_timestep()`, and
///        what `launch()` does with the published degree-of-freedom count.
///
/// The live degree-of-freedom check is shared with the other thermostats
/// and barostats in `thermostat_dof_helpers.h`; the published-timestep check
/// with the other timestep consumers in `timestep_helpers.h`.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/dof.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/frame/frame.h"

#include "cpu/dynamics/thermostat_dof_helpers.h"
#include "cpu/dynamics/timestep_helpers.h"

using namespace ATV;

// A zero / negative / non-finite setpoint, coupling time or step would make
// the chain mass Q = N k_B T tau^2 vanish: refused at construction, the same
// refusal as cuda::md::NoseHoover.
TEST(NoseHoover, ConstructorRejectsNonPositiveOrNonFiniteParameters) {
    using cpu::md::NoseHoover;
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(NoseHoover(0.0, 100.0, 1.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(-5.0, 100.0, 1.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(300.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(300.0, 100.0, 0.0), std::invalid_argument);
    EXPECT_THROW(NoseHoover(inf, 100.0, 1.0), std::invalid_argument);
}

TEST(NoseHoover, SetTTargetRejectsNonPositive) {
    cpu::md::NoseHoover nh(300.0, 100.0, 1.0);
    EXPECT_THROW(nh.set_T_target(0.0), std::invalid_argument);
    EXPECT_NO_THROW(nh.set_T_target(250.0));
}

TEST(NoseHoover, SetTimestepReplacesConstructorTimestep) {
    atv_test::dynamics::expect_consumer_uses_published_timestep(
        [](double dt) { return cpu::md::NoseHoover(300, 100, dt); },
        md::Phase::initial_integrate);
}

TEST(NoseHoover, LaunchUsesUpdatedConstraintDofWithoutRebuilding) {
    atv_test::dynamics::expect_launch_uses_live_dof_count(
        cpu::md::NoseHoover{300.0, 100.0, 1.0},
        cpu::md::NoseHoover{300.0, 100.0, 1.0}, md::Phase::initial_integrate);
}

// With zero published DOF `launch()` leaves velocities alone and does not
// poison the chain for a later valid DOF publication.
TEST(NoseHoover, LaunchWithZeroDofLeavesVelocitiesAndChain) {
    cpu::Context context;
    cpu::Frame single(1);
    single.span(kAtom_mass)[0] = 39.9;
    single.span(kAtom_vx)[0] = 0.01;
    single.span(kAtom_vy)[0] = -0.02;
    cpu::publish_global_dof(context, single, 0);
    ASSERT_EQ(context.md.n_dof_global, 0);
    cpu::md::NoseHoover thermostat(300, 100, 1);
    thermostat.build({context, single});
    for (auto phase :
         {md::Phase::initial_integrate, md::Phase::final_integrate}) {
        thermostat.launch({context, single, slot_of(phase), 0});
        EXPECT_EQ(single.span(kAtom_vx)[0], 0.01);
        EXPECT_EQ(single.span(kAtom_vy)[0], -0.02);
        EXPECT_EQ(single.span(kAtom_vz)[0], 0);
    }

    // A later valid DOF publication must see an unpoisoned thermostat chain.
    cpu::Frame pair(2);
    for (int i = 0; i < 2; ++i) {
        pair.span(kAtom_mass)[i] = 39.9;
        pair.span(kAtom_vx)[i] = i ? -0.01 : 0.01;
    }
    auto reference_frame = pair;
    cpu::publish_global_dof(context, pair, 0);
    cpu::md::NoseHoover reference(300, 100, 1);
    reference.build({context, reference_frame});
    thermostat.launch(
        {context, pair, slot_of(md::Phase::initial_integrate), 1});
    reference.launch(
        {context, reference_frame, slot_of(md::Phase::initial_integrate), 1});
    for (int i = 0; i < 2; ++i) {
        EXPECT_TRUE(std::isfinite(pair.span(kAtom_vx)[i]));
        EXPECT_DOUBLE_EQ(pair.span(kAtom_vx)[i],
                         reference_frame.span(kAtom_vx)[i]);
    }
    EXPECT_GT(std::abs(pair.span(kAtom_vx)[0] - 0.01), 1e-12);
}
