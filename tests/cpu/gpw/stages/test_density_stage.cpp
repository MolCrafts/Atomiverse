/// @file tests/cpu/gpw/stages/test_density_stage.cpp
/// @brief Unit tests of `cpu::gpw::DensityStage` (cpu/gpw/stages/density_stage.h): the
///        GPW SCF density stage binds to its `gpw::Phase` slot and publishes
///        its component name.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/stages/density_stage.h"

using ATV::cpu::gpw::DensityStage;

TEST(DensityStage, DefaultBindingsTargetDensityPhase)
{
    bool skip = false;
    auto nop = [] {};
    DensityStage stage(nop, skip);
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::density));
}

TEST(DensityStage, NameIsGpwDensityStage)
{
    bool skip = false;
    auto nop = [] {};
    DensityStage stage(nop, skip);
    EXPECT_EQ(stage.name(), "gpw_density_stage");
}

TEST(DensityStage, LaunchPreservesAcceptedDensityWhenGateHolds)
{
    bool skip = false;
    int updates = 0;
    DensityStage stage([&] { ++updates; }, skip);
    ATV::cpu::Frame frame(1);
    ATV::cpu::Context context;
    const int phase = ATV::slot_of(ATV::gpw::Phase::density);
    stage.launch({context, frame, phase, 0});
    ASSERT_EQ(updates, 1);
    skip = true; // NOLINT(clang-analyzer-deadcode.DeadStores): the stage reads it through a reference
    stage.launch({context, frame, phase, 1});
    EXPECT_EQ(updates, 1);
}
