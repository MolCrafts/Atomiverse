/// @file tests/cpu/gpw/stages/test_mix_stage.cpp
/// @brief Unit tests of `cpu::gpw::MixStage` (cpu/gpw/stages/mix_stage.h): the
///        GPW SCF mix stage binds to its `gpw::Phase` slot and publishes
///        its component name.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/gpw/stages/mix_stage.h"

using ATV::cpu::gpw::MixStage;

TEST(MixStage, DefaultBindingsTargetMixPhase) {
    bool skip = false;
    auto nop = []() {};
    MixStage stage(nop, skip);
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::mix));
}

TEST(MixStage, NameIsGpwMixStage) {
    bool skip = false;
    auto nop = []() {};
    MixStage stage(nop, skip);
    EXPECT_EQ(stage.name(), "gpw_mix_stage");
}
