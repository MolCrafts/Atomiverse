#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_tether.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"

#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::md::FixSpringTether;

TEST(FixSpringTether, ConstructorRejectsInvalidParameters)
{
    const auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((FixSpringTether{0, {0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{inf, {0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{1, {}}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{1, {0, inf, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{1, {0, 0, 0}, -1}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{1, {0, 0, 0}, inf}), std::invalid_argument);
    EXPECT_THROW((FixSpringTether{1, {0, 0, 0}, 0, 0}), std::invalid_argument);
}

TEST(FixSpringTether, BuildRejectsInvalidSelectionAndMass)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    FixSpringTether spring(2, {0, 0, 0}, 1, 2);
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);

    cpu::Frame wide(2);
    wide.span(kAtom_mass)[0] = 1;
    wide.span(kAtom_mass)[1] = 1;
    wide.block("atoms").insert("group_mask", {ColDType::Int, 2, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    wide.span(cpu::kAtomGroupMask)(0, 1) = 2; // A flat read would select the second atom.
    EXPECT_THROW(spring.build({ctx, wide}), std::invalid_argument);

    auto& atoms = f.block("atoms");
    atoms.insert("group_mask", {ColDType::Storage, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    atoms.insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, 0, kDynamicFieldId});
    f.span(kAtom_mass)[0] = 1;
    f.span(cpu::kAtomGroupMask)[0] = 2;
    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    atoms.erase("group_mask");
    atoms.insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    for (const int mask : {-1, 1})
    {
        f.span(cpu::kAtomGroupMask)[0] = mask;
        EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    }
    f.span(cpu::kAtomGroupMask)[0] = 2;
    for (const auto m : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        f.span(kAtom_mass)[0] = m;
        EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
    }
}

TEST(FixSpringTether, BuildRejectsRespa)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    FixSpringTether spring(1, {0, 0, 0});
    md::Respa respa({2});
    ctx.md.respa = &respa;
    EXPECT_THROW(spring.build({ctx, f}), std::runtime_error);
}

TEST(FixSpringTether, InitializeForcesAddsMassSharesWithoutVirial)
{
    // LAMMPS 22 Jul 2025, units lj, periodic cube 10, pair zero, run 0,
    // fix t all spring tether 2 4.015625 NULL 1.5 2. f_t, f_t[1:4], dump fx,fz.
    cpu::Context ctx;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 3;
    f.span(kAtom_x)[0] = 9.96875;
    f.span(kAtom_x)[1] = 0.03125;
    f.span(kAtom_image)(1, 0) = 1;
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_y)[1] = 3;
    f.span(kAtom_z)[0] = 2;
    f.span(kAtom_z)[1] = 4;
    f.span(kAtom_fx)[0] = 1;
    f.span(kAtom_fy)[1] = 2;
    f.meta.get(kEnergy) = 3;
    f.meta.get(kStress)[3] = 7;
    const auto stress = f.meta.get(kStress);
    FixSpringTether spring(2, {4.015625, std::nullopt, 1.5}, 2);
    spring.build({ctx, f});
    spring.initialize_forces({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + 18.701778718652967, 1e-12);
    EXPECT_NEAR(spring.signed_force(), 8.649110640673516, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 1 - 2.051316701949486, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -6.153950105848458, 1e-12);
    EXPECT_EQ(f.span(kAtom_fy)[1], 2);
    EXPECT_NEAR(f.span(kAtom_fz)[0], -0.6837722339831621, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[1], -2.0513167019494865, 1e-12);
    EXPECT_EQ(f.meta.get(kStress), stress);
}

TEST(FixSpringTether, LaunchTracksCurrentMaskAndSignedImagesAfterSort)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    auto cell = Mat3::cubic(8);
    cell(0, 1) = 2;
    cell(0, 2) = 1;
    cell(1, 2) = -1;
    f.box = cpu::Box(cell);
    f.block("atoms").insert("group_mask", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    f.span(cpu::kAtomGroupMask)[0] = 3;
    f.span(cpu::kAtomGroupMask)[1] = 1;
    f.span(kAtom_mass)[0] = 3;
    f.span(kAtom_mass)[1] = 1;
    f.span(kAtom_image)(0, 0) = -1;
    f.span(kAtom_image)(0, 1) = 1;
    f.span(kAtom_image)(0, 2) = -2;
    f.span(kAtom_x)[1] = 4;
    f.rebuild_tag_index(0, 2);
    FixSpringTether spring(2, {0, 0, 0}, 0, 2);
    spring.build({ctx, f});
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    spring.launch({ctx, f, 0, 0});
    // H (-1,1,-2) = (-8,10,-16), hence F = -2 H n.
    EXPECT_EQ(spring.com(), (std::array<double, 3>{-8, 10, -16}));
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 16);
    EXPECT_EQ(f.span(kAtom_fy)[1], -20);
    EXPECT_EQ(f.span(kAtom_fz)[1], 32);
    f.span(cpu::kAtomGroupMask)[0] = 2;
    f.span(kAtom_mass)[1] = 2;
    spring.launch({ctx, f, 0, 1});
    EXPECT_EQ(spring.com()[0], -4);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 8. / 3, 1e-12);
}

TEST(FixSpringTether, LaunchComputesCompressionWithEnergyOnly)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = 2;
    f.span(kAtom_fx)[0] = -1;
    FixSpringTether spring(2, {0, 0, 0}, 5);
    spring.build({ctx, f});
    spring.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(f.span(kAtom_fx)[0], -1);
    EXPECT_EQ(f.meta.get(kEnergy), 9);
    EXPECT_EQ(spring.force()[0], 6);
    EXPECT_EQ(spring.reaction()[0], -6);
    EXPECT_EQ(spring.signed_force(), -6);
}

TEST(FixSpringTether, LaunchUsesFlooredRadiusAndActualForceMagnitude)
{
    // LAMMPS 22 Jul 2025, same two atoms as the initialization pin,
    // equivalent COM x = 10.015625. spring tether 2 X NULL NULL 1, run 0, f_t and f_t[4].
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 4;
    f.span(kAtom_x)[0] = 10.015625;
    for (const double x : {10.015625, 10.01562499995})
    {
        FixSpringTether spring(2, {x, std::nullopt, std::nullopt}, 1);
        spring.build({ctx, f});
        spring.launch({ctx, f, 0, 0});
        EXPECT_NEAR(spring.last_energy(), 0.9999999998, 1e-13);
        EXPECT_NEAR(spring.signed_force(), x == 10.015625 ? 0 : -0.9999823190719787, 1e-12);
    }
}
