/// @brief Unit checks of rigid geometry, projection and the two integration phases.
#include "atomiverse/cpu/dynamics/rigid_nvt.h"
#include "atomiverse/cpu/frame/body_id.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::md::RigidNVT;

// Two unit masses at +/- x, drifting at unit speed, spinning about z
// at one radian per time unit, plus radial motion that must be projected out.
cpu::Frame rotor()
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10);
    frame.block("atoms").insert("body_id", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (int i = 0; i < 2; ++i)
    {
        frame.span(cpu::kAtomBodyId)[i] = 9;
        frame.span(kAtom_tag)[i] = 7 - i;
        frame.span(kAtom_type)[i] = i;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 4 + 2 * i;
        frame.span(kAtom_vx)[i] = 2 * i;
        frame.span(kAtom_vy)[i] = 2 * i - 1;
    }
    return frame;
}

TEST(RigidNVT, ConstructorRejectsInvalidBaths)
{
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(RigidNVT(bad, 1, 1), std::invalid_argument);
        EXPECT_THROW(RigidNVT(1, bad, 1), std::invalid_argument);
        EXPECT_THROW(RigidNVT(1, 1, bad), std::invalid_argument);
    }
    EXPECT_THROW(RigidNVT(1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(RigidNVT(1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(RigidNVT(1, 1, 1, 1, 1, 4), std::invalid_argument);
}

TEST(RigidNVT, NConstraintsRechecksMembershipAndTags)
{
    auto frame = rotor();
    cpu::Context ctx;
    RigidNVT rb(1, 1, 0.1);
    EXPECT_EQ(rb.n_constraints(ctx, frame), 1);
    frame.span(cpu::kAtomBodyId)[0] = 12;
    EXPECT_THROW((void)rb.n_constraints(ctx, frame), std::invalid_argument);
    frame.span(cpu::kAtomBodyId)[0] = 9;
    frame.span(kAtom_tag)[0] = 6;
    EXPECT_THROW((void)rb.n_constraints(ctx, frame), std::invalid_argument);
    frame.span(kAtom_tag)[0] = 7;
    frame.span(kAtom_x)[0] = 6;
    EXPECT_THROW((void)rb.n_constraints(ctx, frame), std::invalid_argument);
}

TEST(RigidNVT, CountConstraintsByTypeUsesLowestTag)
{
    auto frame = rotor();
    std::vector<BigInt> counts{3};
    RigidNVT(1, 1, 0.1).count_constraints_by_type(cpu::Context{}, frame, counts);
    EXPECT_EQ(counts, (std::vector<BigInt>{3, 1}));
}

TEST(RigidNVT, BuildProjectsOffRadialMotionAndNullSpin)
{
    auto frame = rotor();
    cpu::Context ctx;
    ctx.md.n_dof_global = 2;
    RigidNVT rb(1, 1, 0.1);
    rb.build({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_vx)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_vx)[1], 1);
    EXPECT_EQ(rb.angular_velocities(), (std::vector<std::array<double, 3>>{{0, 0, 1}}));
    EXPECT_DOUBLE_EQ(rb.translational_energy(), 1);
    EXPECT_DOUBLE_EQ(rb.rotational_energy(), 1);
    EXPECT_DOUBLE_EQ(rb.temperature(), 2);
}

TEST(RigidNVT, LaunchInitialRotatesFreeDimerAfterRowPermutation)
{
    auto frame = rotor();
    cpu::Context ctx;
    ctx.md.n_dof_global = 2;
    RigidNVT rb(1, 1, 0.1);
    rb.build({ctx, frame});
    const TagInt tags[]{6, 7};
    ASSERT_TRUE(frame.restore_import_order(tags, 2));
    rb.launch({ctx, frame, slot_of(md::Phase::initial_integrate), 1});
    // Exact free rotor solution. Initial chain rates vanish.
    EXPECT_NEAR(frame.span(kAtom_x)[0], 5.1 + std::cos(0.1), 1.e-13);
    EXPECT_NEAR(frame.span(kAtom_y)[0], std::sin(0.1), 1.e-13);
}

TEST(RigidNVT, LaunchFinalAppliesUpdatedSingleLinkBeforeForce)
{
    auto frame = rotor();
    cpu::Context ctx;
    ctx.md.n_dof_global = 2;
    RigidNVT rb(1, 1, 0.1, 1, 2, 5);
    rb.build({ctx, frame});
    rb.launch({ctx, frame, slot_of(md::Phase::initial_integrate), 1});
    const TagInt tags[]{6, 7};
    ASSERT_TRUE(frame.restore_import_order(tags, 2));
    frame.span(kAtom_fx)[0] = frame.span(kAtom_fx)[1] = 2;
    rb.launch({ctx, frame, slot_of(md::Phase::final_integrate), 1});
    // Q_t=3, G_t=(2-3)/3, G_r=0. Equal forces give no torque.
    EXPECT_NEAR(rb.com_velocities().front()[0], std::exp(0.01 / 6) + 0.1, 1.e-13);
    EXPECT_NEAR(frame.span(kAtom_vy)[0], std::cos(0.1), 1.e-13);
}
} // namespace
