/// @file tests/cpu/vibration/test_hessian_accumulator.cpp
/// @brief Unit tests of `cpu::vib::HessianAccumulator`
///        (cpu/vibration/hessian_accumulator.h).

#include <gtest/gtest.h>

#include "atomiverse/cpu/vibration/hessian_accumulator.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

/// Build-time validation finds the Hessian consumer through this probe; the
/// `Component` default (false) is tested in cpu/component/test_component.cpp.
TEST(HessianAccumulator, ProvidesHessianIsTrue) {
    ATV::cpu::vib::HessianWorkspace ws;
    ATV::cpu::vib::HessianAccumulator acc{&ws};
    EXPECT_TRUE(acc.provides_hessian());
}
