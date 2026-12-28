/// @file tests/cpu/dynamics/test_parrinello_rahman_npt.cpp
/// @brief Unit tests of `cpu::md::ParrinelloRahmanNPT`
///        (cpu/dynamics/parrinello_rahman_npt.h).
///
/// The live degree-of-freedom check is shared with the other thermostats
/// and barostats in `thermostat_dof_helpers.h`.

#include <cmath>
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

TEST(ParrinelloRahmanNPT, ConstructorRejectsOutOfRangeValues)
{
    using cpu::md::ParrinelloRahmanNPT;
    const double nan = std::nan("");
    EXPECT_THROW(ParrinelloRahmanNPT(0, 0, 100, 1000, 1), std::invalid_argument);
    EXPECT_THROW(ParrinelloRahmanNPT(300, nan, 100, 1000, 1), std::invalid_argument);
    EXPECT_THROW(ParrinelloRahmanNPT(300, 0, 0, 1000, 1), std::invalid_argument);
    EXPECT_THROW(ParrinelloRahmanNPT(300, 0, 100, 0, 1), std::invalid_argument);
    EXPECT_THROW(ParrinelloRahmanNPT(300, 0, 100, 1000, 0), std::invalid_argument);
    EXPECT_THROW(ParrinelloRahmanNPT(300, 0, 100, 1000, 1, 0.0), std::invalid_argument);
}

TEST(ParrinelloRahmanNPT, SetChainsRejectsShortOrRunningChains)
{
    cpu::md::ParrinelloRahmanNPT pr{300.0, 0.0, 100.0, 1000.0, 1.0};
    EXPECT_THROW(pr.set_chains(0, 3), std::invalid_argument);
    EXPECT_THROW(pr.set_chains(3, 0), std::invalid_argument);
    EXPECT_THROW(pr.set_drag(-0.5), std::invalid_argument);
    pr.set_chains(2, 4);
    EXPECT_EQ(pr.mtchain(), 2);
    EXPECT_EQ(pr.mpchain(), 4);
    cpu::Context context;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(10);
    for (int i = 0; i < 3; ++i)
        frame.span(kAtom_mass)[i] = 1.0;
    pr.build({context, frame});
    EXPECT_THROW(pr.set_chains(3, 3), std::logic_error);
}
