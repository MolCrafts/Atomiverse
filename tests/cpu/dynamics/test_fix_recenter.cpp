#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_recenter.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::md::FixRecenter;
using Axis = FixRecenter::Axis;

TEST(FixRecenter, LaunchUsesTriclinicImagesAndChangesOnlyPositions)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    auto h = Mat3::diagonal(8, 6, 4);
    h(0, 1) = 2;
    f.box = cpu::Box(h);
    f.span(kAtom_image)(0, 1) = 1;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 3;
    f.span(kAtom_vx)[1] = 7;
    f.span(kAtom_fx)[1] = 9;
    FixRecenter fix({Axis::initial, Axis::disabled, 4.0});
    fix.build({ctx, f});
    // Initially H n = (2,6,0) on atom 0. Atom 1 then drifts by 4 in x,
    // moving the center by 3. Translation (-3,0,4) has length 5.
    f.span(kAtom_x)[1] = 4;
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.com(), (std::array{3.5, 1.5, 0.0}));
    EXPECT_EQ(fix.shift(), (std::array{-3.0, 0.0, 4.0}));
    EXPECT_DOUBLE_EQ(fix.distance(), 5);
    EXPECT_EQ(f.span(kAtom_x)[0], -3);
    EXPECT_EQ(f.span(kAtom_x)[1], 1);
    EXPECT_EQ(f.span(kAtom_y)[0], 0);
    EXPECT_EQ(f.span(kAtom_z)[1], 4);
    EXPECT_EQ(f.span(kAtom_image)(0, 1), 1);
    EXPECT_EQ(f.span(kAtom_vx)[1], 7);
    EXPECT_EQ(f.span(kAtom_fx)[1], 9);
}

TEST(FixRecenter, ConstructorKeepsAxisChoicesAndOnlyDistinctShiftBits)
{
    const FixRecenter::Target target{Axis::initial, Axis::disabled, 0.0};
    const FixRecenter fix(target, 1, 2);
    EXPECT_EQ(fix.target(), target);
    EXPECT_EQ(fix.group_mask(), 1);
    EXPECT_EQ(fix.shift_mask(), 2);
    EXPECT_FALSE(FixRecenter(target, 1, 1).shift_mask());
}

TEST(FixRecenter, ConstructorRejectsInvalidTargetsAndMasks)
{
    const auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((FixRecenter{{inf, Axis::disabled, Axis::initial}}), std::invalid_argument);
    EXPECT_THROW((FixRecenter{{}, 0}), std::invalid_argument);
    EXPECT_THROW((FixRecenter{{}, std::nullopt, -1}), std::invalid_argument);
}

TEST(FixRecenter, BuildRequiresNonemptySelectionWithValidMass)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.rebuild_tag_index(0, 1);
    FixRecenter fix({Axis::initial, 0.0, 0.0}, 1);
    f.span(kAtom_mass)[0] = 1;
    EXPECT_THROW(fix.build({ctx, f}), std::invalid_argument);
    f.block("atoms").insert(cpu::kAtomGroupMask.key, {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(cpu::kAtomGroupMask)[0] = -1;
    EXPECT_THROW(fix.build({ctx, f}), std::invalid_argument);
    f.span(cpu::kAtomGroupMask)[0] = 2;
    EXPECT_THROW(fix.build({ctx, f}), std::invalid_argument);
    f.span(cpu::kAtomGroupMask)[0] = 1;
    f.span(kAtom_mass)[0] = 0;
    EXPECT_THROW(fix.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_mass)[0] = std::numeric_limits<StorageReal>::infinity();
    EXPECT_THROW(fix.build({ctx, f}), std::invalid_argument);
}

TEST(FixRecenter, BuildRejectsMultipleTimeSteps)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    md::Respa respa({2});
    ctx.md.respa = &respa;
    FixRecenter fix({1.0, Axis::disabled, Axis::disabled});
    EXPECT_THROW(fix.build({ctx, f}), std::runtime_error);
}

TEST(FixRecenter, LaunchTracksDisjointGroupsAcrossSort)
{
    cpu::Context ctx;
    cpu::Frame f(3);
    f.block("atoms").insert(cpu::kAtomGroupMask.key, {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    for (int i = 0; i < 3; ++i)
    {
        f.span(cpu::kAtomGroupMask)[i] = 1 << i;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = i + 1;
    }
    f.rebuild_tag_index(0, 3);
    FixRecenter fix({4.0, Axis::disabled, Axis::disabled}, 1, 2);
    fix.build({ctx, f});
    const TagInt order[] = {2, 0, 1};
    ASSERT_TRUE(f.restore_import_order(order, 3));
    fix.launch({ctx, f, 0, 0});
    // Only tag 1 receives the displacement 4 - x(tag 0) = 3.
    EXPECT_EQ(fix.com()[0], 1);
    EXPECT_EQ(f.span(kAtom_x)[0], 3);
    EXPECT_EQ(f.span(kAtom_x)[1], 1);
    EXPECT_EQ(f.span(kAtom_x)[2], 5);
}

TEST(FixRecenter, LaunchMovesOnlyTheOverlapFractionOfMeasuredMass)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    f.block("atoms").insert(cpu::kAtomGroupMask.key, {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(cpu::kAtomGroupMask)[0] = 1;
    f.span(cpu::kAtomGroupMask)[1] = 3;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 3;
    f.rebuild_tag_index(0, 2);
    FixRecenter fix({4.0, Axis::disabled, Axis::disabled}, 1, 2);
    fix.build({ctx, f});
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_x)[0], 0);
    EXPECT_EQ(f.span(kAtom_x)[1], 4);
    // The moved atom carries 3/4 of the mass. Another unit of shift remains.
    fix.launch({ctx, f, 0, 1});
    EXPECT_EQ(fix.com()[0], 3);
    EXPECT_EQ(fix.shift()[0], 1);
}

TEST(FixRecenter, DestroyReleasesOnlyTheOwnerAndBuildRecapturesInitialCenter)
{
    cpu::Context ctx;
    cpu::Context other;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    FixRecenter fix({Axis::initial, Axis::disabled, Axis::disabled});
    fix.build({ctx, f});
    fix.destroy({other, f});
    EXPECT_THROW(fix.build({other, f}), std::runtime_error);
    f.span(kAtom_x)[0] = 2;
    fix.launch({ctx, f, 0, 0});
    EXPECT_EQ(fix.shift()[0], -2);
    fix.destroy({ctx, f});
    f.span(kAtom_x)[0] = 6;
    fix.build({other, f});
    EXPECT_EQ(fix.com()[0], 0);
    EXPECT_EQ(fix.distance(), 0);
    fix.launch({other, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_x)[0], 6);
}
