/// @file tests/cpu/gpw/stages/test_ks_build_stage.cpp
/// @brief Unit tests of `cpu::gpw::KsBuildStage` (cpu/gpw/stages/ks_build_stage.h): the
///        GPW SCF KS-build stage binds to its `gpw::Phase` slot and publishes
///        its component name.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/gpw/stages/ks_build_stage.h"

using ATV::cpu::gpw::KsBuildStage;

TEST(KsBuildStage, DefaultBindingsTargetKsBuildPhase) {
    auto nop = []() {};
    KsBuildStage stage(nop);
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::ks_build));
}

TEST(KsBuildStage, NameIsGpwKsBuildStage) {
    auto nop = []() {};
    KsBuildStage stage(nop);
    EXPECT_EQ(stage.name(), "gpw_ks_build_stage");
}
