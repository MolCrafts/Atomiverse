/// @file tests/cpu/gpw/stages/test_diagonalize_stage.cpp
/// @brief Unit tests of `cpu::gpw::DiagonalizeStage` (cpu/gpw/stages/diagonalize_stage.h): the
///        GPW SCF diagonalize stage binds to its `gpw::Phase` slot and publishes
///        its component name.

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/gpw/stages/diagonalize_stage.h"

using ATV::cpu::gpw::DiagonalizeStage;

TEST(DiagonalizeStage, DefaultBindingsTargetDiagonalizePhase) {
    bool skip = false;
    auto nop = []() {};
    DiagonalizeStage stage(nop, skip);
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::gpw::Phase::diagonalize));
}

TEST(DiagonalizeStage, NameIsGpwDiagonalizeStage) {
    bool skip = false;
    auto nop = []() {};
    DiagonalizeStage stage(nop, skip);
    EXPECT_EQ(stage.name(), "gpw_diagonalize_stage");
}
