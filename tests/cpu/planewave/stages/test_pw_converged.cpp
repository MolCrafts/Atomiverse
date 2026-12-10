/// @file tests/cpu/planewave/stages/test_pw_converged.cpp
/// @brief Unit tests of `cpu::pw::PwConverged` (cpu/planewave/stages/pw_converged.h).

#include <gtest/gtest.h>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/planewave/stages/pw_converged.h"

using ATV::cpu::pw::PwConverged;

// The default binding targets the matching pw::Phase slot of the SCF loop.
TEST(PwConverged, DefaultBindingsTargetCheckSlot) {
    const bool converged = false;
    const PwConverged stage(converged);
    const auto bindings = stage.default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].kind, ATV::PhaseKind::SCF);
    EXPECT_EQ(bindings[0].phase, ATV::slot_of(ATV::pw::Phase::check));
}
