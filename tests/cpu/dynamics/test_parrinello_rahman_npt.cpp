/// @file tests/cpu/dynamics/test_parrinello_rahman_npt.cpp
/// @brief Unit tests of `cpu::md::ParrinelloRahmanNPT`
///        (cpu/dynamics/parrinello_rahman_npt.h).
///
/// The live degree-of-freedom check is shared with the other thermostats
/// and barostats in `thermostat_dof_helpers.h`.

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/parrinello_rahman_npt.h"

#include "cpu/dynamics/thermostat_dof_helpers.h"

using namespace ATV;

TEST(ParrinelloRahmanNPT, LaunchUsesUpdatedConstraintDofWithoutRebuilding)
{
    atv_test::dynamics::expect_launch_uses_live_dof_count(cpu::md::ParrinelloRahmanNPT{300.0, 0.0, 100.0, 1000.0, 1.0},
                                                          cpu::md::ParrinelloRahmanNPT{300.0, 0.0, 100.0, 1000.0, 1.0},
                                                          md::Phase::initial_integrate);
}

TEST(ParrinelloRahmanNPT, RequiresSystemStressIsTrue)
{
    cpu::md::ParrinelloRahmanNPT pr{300.0, 0.0, 100.0, 1000.0, 1.0};
    EXPECT_TRUE(pr.requires_system_stress());
}

TEST(ParrinelloRahmanNPT, BuildRejectsZeroMass)
{
    cpu::Context context;
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    cpu::md::ParrinelloRahmanNPT pr{300.0, 0.0, 100.0, 1000.0, 1.0};
    EXPECT_THROW(pr.build({context, frame}), std::invalid_argument);
}
