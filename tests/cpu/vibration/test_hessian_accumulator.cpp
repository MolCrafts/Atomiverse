/// @file tests/cpu/vibration/test_hessian_accumulator.cpp
/// @brief Unit tests of `cpu::vib::HessianAccumulator`
///        (cpu/vibration/hessian_accumulator.h).

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/vibration/hessian_accumulator.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

/// Build-time validation finds the Hessian consumer through this probe; the
/// `Component` default (false) is tested in cpu/component/test_component.cpp.
TEST(HessianAccumulator, ProvidesHessianIsTrue) {
    ATV::cpu::vib::HessianWorkspace ws;
    ATV::cpu::vib::HessianAccumulator acc{&ws};
    EXPECT_TRUE(acc.provides_hessian());
}

TEST(HessianAccumulator, LaunchDividesForceDifferenceByFullSeparation) {
    using namespace ATV;
    cpu::Frame frame(1);
    cpu::Context ctx;
    cpu::vib::HessianWorkspace ws;
    ws.displacement = 0.125;
    ws.allocate(1);
    cpu::vib::HessianAccumulator acc{&ws};
    frame.span(kAtom_fx)[0] = 1;
    frame.span(kAtom_fy)[0] = 0;
    frame.span(kAtom_fz)[0] = 0;
    acc.launch({ctx, frame, 0, 0});
    frame.span(kAtom_fx)[0] = 2;
    acc.launch({ctx, frame, 0, 1});
    EXPECT_DOUBLE_EQ(ws.hessian(0, 0), 4);
}
