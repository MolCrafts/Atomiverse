/// @file tests/cpu/planewave/stages/test_diagonalize_stage.cpp
/// @brief Unit tests of `cpu::pw::DiagonalizeStage` (cpu/planewave/stages/diagonalize_stage.h).

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/planewave/stages/diagonalize_stage.h"

using ATV::cpu::pw::DiagonalizeStage;

// The default binding targets the matching pw::Phase slot of the SCF loop.
TEST(DiagonalizeStage, DefaultBindingsTargetDiagonalizeSlot) {
    const DiagonalizeStage stage([]() {});
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::pw::Phase::diagonalize));
}
