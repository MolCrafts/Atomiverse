/// @file tests/cpu/dynamics/test_nph_integrator.cpp
/// @brief Unit tests of `cpu::md::NphIntegrator` (cpu/dynamics/nph_integrator.h).
///
/// The live degree-of-freedom check is shared with the other thermostats
/// and barostats in `thermostat_dof_helpers.h`.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/nph_integrator.h"

#include "cpu/dynamics/thermostat_dof_helpers.h"

using namespace ATV;

TEST(NphIntegrator, LaunchUsesUpdatedConstraintDofWithoutRebuilding) {
    atv_test::dynamics::expect_launch_uses_live_dof_count(
        cpu::md::NphIntegrator{0.0, 1000.0, 1.0, 100.0},
        cpu::md::NphIntegrator{0.0, 1000.0, 1.0, 100.0},
        md::Phase::initial_integrate);
}

TEST(NphIntegrator, RequiresSystemStressIsTrue) {
    cpu::md::NphIntegrator nph{0.0, 1000.0, 1.0};
    EXPECT_TRUE(nph.requires_system_stress());
}
