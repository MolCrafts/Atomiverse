/// @file tests/cpu/dynamics/test_velocity_verlet.cpp
/// @brief Unit tests of `cpu::md::VelocityVerlet`
///        (cpu/dynamics/velocity_verlet.h): the timestep it publishes and
///        the image handling of the `initial_integrate` drift.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"

namespace {

constexpr double kDt = 0.5; // [fs] — the nuclear timestep under test

} // namespace

TEST(VelocityVerlet, AsTimestepProviderPublishesConstructorTimestep) {
    ATV::cpu::md::VelocityVerlet vv{kDt};
    const ATV::cpu::TimestepProvider* p = vv.as_timestep_provider();
    ASSERT_NE(p, nullptr) << "VelocityVerlet must be a TimestepProvider";
    EXPECT_DOUBLE_EQ(p->timestep(), kDt);
}

// An owned atom that crosses the box face stays unwrapped (no wrap until the
// neighbor rebuild) and ghost rows are not moved.
TEST(VelocityVerlet, LaunchLeavesBoxCrossingUnwrapped) {
    ATV::cpu::Frame frame(1);
    frame.box = ATV::cpu::Box::cubic(10);
    frame.span(ATV::kAtom_x)[0] = 9.9;
    frame.span(ATV::kAtom_vx)[0] = 1;
    frame.span(ATV::kAtom_mass)[0] = 1;
    frame.grow(4);
    frame.set_nghost(1);
    frame.span(ATV::kAtom_x)[1] = -.1;
    ATV::cpu::Context context;
    ATV::cpu::md::VelocityVerlet integrator(.2);
    integrator.launch(
        {context, frame, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
    EXPECT_NEAR(frame.span(ATV::kAtom_x)[0], 10.1, 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_x)[1], -.1);
}
