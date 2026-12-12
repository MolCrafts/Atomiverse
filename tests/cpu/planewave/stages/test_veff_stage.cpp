/// @file tests/cpu/planewave/stages/test_veff_stage.cpp
/// @brief Unit tests of `cpu::pw::VeffStage` (cpu/planewave/stages/veff_stage.h).

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/planewave/stages/veff_stage.h"

using ATV::cpu::pw::VeffStage;

// The default binding targets the matching pw::Phase slot of the SCF loop.
TEST(VeffStage, DefaultBindingsTargetVeffSlot) {
    const VeffStage stage([]() {});
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::pw::Phase::veff));
}
