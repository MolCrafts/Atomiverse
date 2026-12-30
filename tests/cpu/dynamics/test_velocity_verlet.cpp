/// @file tests/cpu/dynamics/test_velocity_verlet.cpp
/// @brief Unit tests of `cpu::md::VelocityVerlet`
///        (cpu/dynamics/velocity_verlet.h): the timestep it publishes and
///        the image handling of the `initial_integrate` drift.

#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"

namespace
{

constexpr double kDt = 0.5; // [fs] — the nuclear timestep under test

} // namespace

TEST(VelocityVerlet, AsTimestepProviderPublishesConstructorTimestep)
{
    ATV::cpu::md::VelocityVerlet vv{kDt};
    const ATV::cpu::TimestepProvider* p = vv.as_timestep_provider();
    ASSERT_NE(p, nullptr) << "VelocityVerlet must be a TimestepProvider";
    EXPECT_DOUBLE_EQ(p->timestep(), kDt);
}

// An owned atom that crosses the box face stays unwrapped (no wrap until the
// neighbor rebuild) and ghost rows are not moved.
TEST(VelocityVerlet, LaunchLeavesBoxCrossingUnwrapped)
{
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
    integrator.launch({context, frame, ATV::slot_of(ATV::md::Phase::initial_integrate), 0});
    EXPECT_NEAR(frame.span(ATV::kAtom_x)[0], 10.1, 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(ATV::kAtom_x)[1], -.1);
}

TEST(VelocityVerlet, LaunchSkipsBothKicksAndDriftForMasslessRows)
{
    using namespace ATV;
    cpu::Context context;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 0;
    f.span(kAtom_fx)[0] = 3;
    f.span(kAtom_vx)[0] = 2;
    f.span(kAtom_x)[0] = 1;
    cpu::md::VelocityVerlet vv(kDt);
    for (auto phase : {md::Phase::initial_integrate, md::Phase::final_integrate})
    {
        vv.launch({context, f, slot_of(phase), 0});
        EXPECT_EQ(f.span(kAtom_vx)[0], 2);
        EXPECT_EQ(f.span(kAtom_x)[0], 1);
    }
}

TEST(VelocityVerlet, BuildRejectsMassThatIsNotPositive)
{
    using namespace ATV;
    cpu::Context context;
    cpu::Frame f(1);
    cpu::md::VelocityVerlet vv(kDt);
    for (double mass : {0., -1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        f.span(kAtom_mass)[0] = mass;
        EXPECT_THROW(vv.build({context, f}), std::invalid_argument);
    }
    // The one zero that VirtualSites declares.
    f.span(kAtom_mass)[0] = 0;
    context.md.n_massless_sites = 1;
    EXPECT_NO_THROW(vv.build({context, f}));
}

TEST(VelocityVerlet, LaunchInitialKickDriftsWithHalfStepVelocity)
{
    using namespace ATV;
    cpu::Context context;
    context.units = units::from_style("lj");
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = i + 1;
        f.span(kAtom_x)[i] = 3;
        f.span(kAtom_vx)[i] = 1;
        f.span(kAtom_fx)[i] = -4;
    }
    cpu::md::VelocityVerlet vv(kDt);
    vv.launch({context, f, slot_of(md::Phase::initial_integrate), 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[1], .5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[1], 3.25);
}

TEST(VelocityVerlet, LaunchFinalKickUsesCurrentForceWithoutDrift)
{
    using namespace ATV;
    cpu::Context context;
    context.units = units::from_style("lj");
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = i + 1;
        f.span(kAtom_y)[i] = 3;
        f.span(kAtom_vy)[i] = -1;
        f.span(kAtom_fy)[i] = 8;
    }
    cpu::md::VelocityVerlet vv(kDt);
    vv.launch({context, f, slot_of(md::Phase::final_integrate), 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_vy)[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vy)[1], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[0], 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_y)[1], 3);
}

// In reduced units a half-kick adds dt F/(2m) = 1 for the mobile row.
// The prescribed rows keep both x and v even before FixMove runs.
TEST(VelocityVerlet, LaunchSkipsPrescribedTypesInBothPhasesAfterReordering)
{
    using namespace ATV;
    cpu::Context context;
    context.units = units::from_style("lj");
    constexpr int driven[] = {0, 7};
    context.md.driven_types = driven;
    cpu::Frame frame(4);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_type)[i] = i == 2 ? 7 : i;
        frame.span(kAtom_mass)[i] = i == 3 ? 0 : 2;
        frame.span(kAtom_x)[i] = 3;
        frame.span(kAtom_vx)[i] = 1;
        frame.span(kAtom_fx)[i] = 8;
    }
    cpu::md::VelocityVerlet vv(kDt);
    vv.launch({context, frame, slot_of(md::Phase::initial_integrate), 0});
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(frame.span(kAtom_vx)[i], i == 1 ? 2 : 1);
        EXPECT_EQ(frame.span(kAtom_x)[i], i == 1 ? 4 : 3);
    }
    const auto before = frame;
    frame.copy_row_from(before, 0, 1);
    frame.copy_row_from(before, 1, 0);
    vv.launch({context, frame, slot_of(md::Phase::final_integrate), 0});
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_EQ(frame.span(kAtom_vx)[i], i == 0 ? 3 : 1);
        EXPECT_EQ(frame.span(kAtom_x)[i], i == 0 ? 4 : 3);
    }
}

TEST(VelocityVerlet, LaunchWithoutPrescribedMotionNeedsNoTypeColumn)
{
    using namespace ATV;
    cpu::Context context;
    cpu::Frame frame(1);
    frame.block("atoms").erase(kAtom_type.key);
    frame.span(kAtom_mass)[0] = 1;
    frame.span(kAtom_vx)[0] = 1;
    cpu::md::VelocityVerlet vv(kDt);
    vv.launch({context, frame, slot_of(md::Phase::initial_integrate), 0});
    EXPECT_EQ(frame.span(kAtom_x)[0], kDt);
}
