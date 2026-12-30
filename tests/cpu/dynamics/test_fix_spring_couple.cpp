#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace
{
using namespace ATV;

struct FixSpringCouple : testing::Test
{
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::md::FixSpringCouple spring{2, 1, 2, {0, std::nullopt, 0}, 1};
    void SetUp() override
    {
        f.box = cpu::Box::cubic(10);
        f.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
        for (int i = 0; i < 2; ++i)
        {
            f.span(cpu::kAtomGroupMask)[i] = i + 1;
            f.span(kAtom_mass)[i] = i + 1;
        }
        f.span(kAtom_x)[1] = 3;
        spring.build({ctx, f});
    }
};
TEST_F(FixSpringCouple, ConstructorRejectsInvalidParameters)
{
    const double inf = std::numeric_limits<double>::infinity();
    using Spring = cpu::md::FixSpringCouple;
    EXPECT_THROW((Spring{1, 1, 1, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 3, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 0, 2, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0, inf}}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0}, -1}), std::invalid_argument);
    EXPECT_THROW((Spring{1, 1, 2, {0}, inf}), std::invalid_argument);
    EXPECT_THROW((Spring{0, 1, 2, {0}}), std::invalid_argument);
    EXPECT_THROW((Spring{inf, 1, 2, {0}}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsInvalidGroupColumn)
{
    auto& atoms = f.block("atoms");
    atoms.restride("group_mask", 2);
    f.span(cpu::kAtomGroupMask)(0, 1) = 2;
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.insert("group_mask", {ColDType::Storage, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    atoms.insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, 0, kDynamicFieldId});
    f.span(cpu::kAtomGroupMask)[0] = 1;
    f.span(cpu::kAtomGroupMask)[1] = 2;
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsUnsetGroupMask)
{
    f.block("atoms").mark_unset("group_mask");
    try
    {
        spring.build({ctx, f});
        FAIL() << "An unset mask must not select the stored groups";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("supply atoms.group_mask"), std::string::npos);
    }
}

TEST_F(FixSpringCouple, BuildRejectsInvalidMass)
{
    for (double m : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_mass)[0] = m;
        EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    }
    f.span(kAtom_mass)[0] = 1;
    f.block("atoms").mark_unset("mass");
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST_F(FixSpringCouple, BuildRejectsRespa)
{
    md::Respa respa({2});
    ctx.md.respa = &respa;
    EXPECT_THROW(spring.build({ctx, f}), std::runtime_error);
}

TEST_F(FixSpringCouple, InitializeForcesAccumulatesWithoutVirial)
{
    f.span(kAtom_fx)[0] = 7;
    f.meta.get(kEnergy) = 3;
    f.meta.get(kStress)[0] = 9;
    const auto stress = f.meta.get(kStress);
    spring.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fx)[0], 11);
    EXPECT_EQ(f.span(kAtom_fx)[1], -4);
    EXPECT_EQ(f.meta.get(kEnergy), 7);
    EXPECT_EQ(f.meta.get(kStress), stress);
}

TEST_F(FixSpringCouple, LaunchClampsCoincidentDistance)
{
    f.span(kAtom_x)[1] = 0;
    spring.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(spring.last_energy(), (1 - 1e-10) * (1 - 1e-10));
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(spring.signed_force(), 0);
}

TEST_F(FixSpringCouple, LaunchRespectsEnergyOnly)
{
    spring.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(spring.last_energy(), 4);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(FixSpringCouple, LaunchRejectsInvalidSelection)
{
    f.meta.get(kEnergy) = 5;
    f.span(kAtom_fx)[0] = 2;
    auto mask = f.span(cpu::kAtomGroupMask);
    for (int bad : {0, -1})
    {
        mask[1] = bad;
        EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
    mask[1] = 2;
    f.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 5);
    EXPECT_EQ(f.span(kAtom_fx)[0], 2);
}

TEST_F(FixSpringCouple, LaunchKeepsSubfloorDisplacement)
{
    constexpr double distance = 0x1p-35;
    f.span(kAtom_x)[1] = distance;
    spring.launch({ctx, f, 0, 0});
    const double expected = 2 * (1e-10 - 1) * distance / 1e-10;
    EXPECT_DOUBLE_EQ(spring.last_energy(), (1 - 1e-10) * (1 - 1e-10));
    EXPECT_DOUBLE_EQ(spring.signed_force(), expected);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -expected);
}

TEST_F(FixSpringCouple, LaunchAtEquilibrium)
{
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_y)[1] = 6;
    spring.launch({ctx, f, 0, 0});
    EXPECT_EQ(spring.last_energy(), 0);
    EXPECT_EQ(spring.signed_force(), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(FixSpringCouple, LaunchTracksMassAndMaskAfterPermutation)
{
    f.rebuild_tag_index(0, 2);
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    EXPECT_EQ(f.span(cpu::kAtomGroupMask)[0], 2);
    // Share the atom at x=3. With mass 3 against 1, C_A=2.25 and C_B=3.
    f.span(cpu::kAtomGroupMask)[0] = 3;
    f.span(kAtom_mass)[0] = 3;
    spring.launch({ctx, f, 0, 0});
    EXPECT_EQ(spring.com_a()[0], 2.25);
    EXPECT_EQ(spring.com_b()[0], 3);
    EXPECT_EQ(spring.signed_force(), -0.5);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.125);
    EXPECT_EQ(f.span(kAtom_fx)[1], -0.125);
}

TEST_F(FixSpringCouple, LaunchCancelsSharedLoadsBeforeAccumulation)
{
    f.span(cpu::kAtomGroupMask)[0] = 3;
    f.span(cpu::kAtomGroupMask)[1] = 3;
    f.span(kAtom_fx)[0] = 1;
    cpu::md::FixSpringCouple offset(1e18, 1, 2, {1, 0, 0});
    offset.build({ctx, f});
    offset.launch({ctx, f, 0, 0});
    EXPECT_EQ(offset.force()[0], -1e18);
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
}
} // namespace
