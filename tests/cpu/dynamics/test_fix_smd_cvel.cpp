#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <cmath>

#include <gtest/gtest.h>
#include <limits>
#include <utility>

using namespace ATV;
using cpu::md::FixSmdCvel;

TEST(FixSmdCvel, ConstructorRejectsInvalidParameters)
{
    const auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((FixSmdCvel{0, 1, {0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{1, inf, {0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{1, 1, {}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{1, 1, {0, inf, 0}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{1, 1, {0, 0, 0}, -1}), std::invalid_argument);
}

TEST(FixSmdCvel, BuildRejectsInvalidTrajectory)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    FixSmdCvel pull(2, 1, {0, 0, 0}, 1, 1);
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    EXPECT_THROW(pull.set_timestep(0), std::invalid_argument);
    pull.set_timestep(0.5);
    f.rebuild_tag_index(0, 1);
    f.span(kAtom_type)[0] = 2;
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 0;
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_mass)[0] = 1;
    md::Respa respa({2});
    ctx.md.respa = &respa;
    EXPECT_THROW(pull.build({ctx, f}), std::runtime_error);
}

TEST(FixSmdCvel, InitializeForcesAddsMassWeightedSpringOnce)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(8);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 3;
    f.span(kAtom_image)(0, 0) = 1;
    f.span(kAtom_y)[1] = 4;
    f.span(kAtom_fx)[1] = 5;
    FixSmdCvel pull(2, 1, {0, std::nullopt, 0}, 1);
    pull.set_timestep(0.5);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(pull.com()[0], 2);
    EXPECT_EQ(pull.com()[1], 3);
    EXPECT_EQ(pull.current_target(), 2);
    EXPECT_EQ(pull.next_target(), 2.5);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.5);
    EXPECT_EQ(f.span(kAtom_fx)[1], 6.5);
    EXPECT_EQ(f.span(kAtom_fy)[1], 0);
    EXPECT_EQ(f.meta.get(kStress)[3], 6);
    EXPECT_EQ(f.meta.get(kEnergy), 1);
    pull.initialize_forces({ctx, f, 0, 0, false, false});
    EXPECT_EQ(pull.accumulated_work(), 1);
    EXPECT_EQ(pull.next_target(), 2.5);
    EXPECT_EQ(f.meta.get(kStress)[3], 6);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.5);
}

TEST(FixSmdCvel, LaunchProjectsWorkAlongInitialDirectionAfterSort)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = 2;
    f.rebuild_tag_index(0, 2);
    FixSmdCvel pull(2, -1, {0, 0, 0}, 0, 1);
    pull.set_timestep(0.5);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    f.span(kAtom_x)[1] = 0;
    f.span(kAtom_y)[1] = 2;
    pull.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fy)[1], -1);
    EXPECT_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_EQ(pull.projected_force(), 0);
    EXPECT_EQ(pull.next_target(), 1);
    pull.initialize_forces({ctx, f, 0, 1});
    pull.launch({ctx, f, 0, 0});
    EXPECT_EQ(pull.next_target(), 1);
    f.span(kAtom_x)[1] = 2;
    f.span(kAtom_y)[1] = 0;
    pull.launch({ctx, f, 0, 1});
    EXPECT_EQ(pull.accumulated_work(), 1);
    EXPECT_EQ(pull.current_target(), 1);
}

TEST(FixSmdCvel, LaunchGuardsSmallRadiusAndKeepsGeometricEnergy)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = 0.0005;
    FixSmdCvel pull(2, 0, {0, 0, 0}, 1);
    pull.set_timestep(0.25);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(pull.force()[0], 0);
    EXPECT_DOUBLE_EQ(pull.last_energy(), 1);
    f.span(kAtom_x)[0] = 2;
    pull.launch({ctx, f, 0, 0});
    EXPECT_LT(pull.force()[0], 0);
    EXPECT_EQ(pull.next_target(), pull.current_target());
    EXPECT_EQ(pull.accumulated_work(), 0);
}

TEST(FixSmdCvel, DestroyReleasesOnlyOwningTrajectory)
{
    cpu::Context ctx;
    cpu::Context other;
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    FixSmdCvel pull(2, 1, {1, 0, 0}, 1);
    pull.set_timestep(0.25);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    pull.destroy({other, f});
    EXPECT_THROW(pull.build({other, f}), std::runtime_error);
    pull.destroy({ctx, f});
    pull.set_timestep(0.5);
    pull.build({other, f});
    pull.initialize_forces({other, f, 0, 0});
    EXPECT_EQ(pull.accumulated_work(), 1);
}

namespace
{
using Axis = FixSmdCvel::Axis;

void select_groups(cpu::Frame& frame, int width = 1, unsigned flags = kColMigrate)
{
    frame.block("atoms").insert(cpu::kAtomGroupMask.key, {ColDType::Int, width, ColGroup::Core, 0, flags});
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(cpu::kAtomGroupMask)(i, 0) = i == 0 ? 2 : 4;
        frame.span(kAtom_mass)[i] = 1;
    }
    frame.rebuild_tag_index(0, frame.nlocal());
}
} // namespace

TEST(FixSmdCvel, ConstructorRejectsInvalidCoupling)
{
    EXPECT_THROW((FixSmdCvel{2, 1, 0, 4, {1.0}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{2, 1, 2, -1, {1.0}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{2, 1, 2, 4, {}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{2, 1, 2, 4, {std::numeric_limits<double>::infinity()}}), std::invalid_argument);
    EXPECT_THROW((FixSmdCvel{2, 1, 2, 4, {static_cast<Axis>(42)}}), std::invalid_argument);
}

TEST(FixSmdCvel, BuildRejectsInvalidCoupledGroups)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    FixSmdCvel pull(2, 1, 2, 4, {1.0});
    pull.set_timestep(0.5);
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    for (const auto& [width, flags] : {std::pair{1, kColNone}, std::pair{2, kColMigrate}})
    {
        cpu::Frame malformed(2);
        select_groups(malformed, width, flags);
        try
        {
            pull.build({ctx, malformed});
            FAIL() << "Accepted invalid group_mask with width " << width;
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_STREQ(error.what(), "FixSMD: supply atoms.group_mask as one integer per atom with kColMigrate");
        }
    }
    select_groups(f);
    for (const int mask : {-1, 0, 6})
    {
        f.span(cpu::kAtomGroupMask)[1] = mask;
        EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    }
    f.span(cpu::kAtomGroupMask)[1] = 4;
    f.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
    f.span(kAtom_mass)[1] = 1;
    const auto tag = f.span(kAtom_tag)[0];
    f.span(kAtom_tag)[1] = tag;
    EXPECT_THROW(pull.build({ctx, f}), std::invalid_argument);
}

TEST(FixSmdCvel, InitializeForcesCouplesUnwrappedCentersWithoutVirial)
{
    cpu::Context ctx;
    cpu::Frame f(3);
    select_groups(f);
    f.box = cpu::Box::cubic(8);
    f.span(kAtom_mass)[2] = 3;
    f.span(kAtom_image)(2, 0) = 1;
    f.span(kAtom_y)[1] = 12;
    f.span(kAtom_z)[2] = 4;
    f.span(kAtom_fx)[2] = 10;
    f.meta.get(kEnergy) = 7;
    FixSmdCvel pull(2, -1, 2, 4, {2.0, 0.0, Axis::disabled}, 1);
    pull.set_timestep(0.5);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    // B = (6,3,3), residual = (4,3,0). K=2 and extension 4 give F=(6.4,4.8,0).
    EXPECT_EQ(pull.com2(), (std::array<double, 3>{6, 3, 3}));
    EXPECT_DOUBLE_EQ(pull.distance(), std::sqrt(54.0));
    EXPECT_DOUBLE_EQ(pull.force()[0], 6.4);
    EXPECT_DOUBLE_EQ(pull.force()[1], 4.8);
    EXPECT_EQ(pull.force()[2], 0);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 6.4, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -1.6, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[2], 5.2, 1e-12);
    EXPECT_EQ(f.meta.get(kEnergy), 23);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
    EXPECT_DOUBLE_EQ(pull.accumulated_work(), 3.2);
    EXPECT_EQ(pull.next_target(), 1.5);
}

TEST(FixSmdCvel, LaunchRestoresBothRowsAndRefreshesMixedDirectionOnce)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    select_groups(f);
    f.span(kAtom_x)[1] = 3;
    FixSmdCvel pull(2, 1, 2, 4, {Axis::automatic, 4.0});
    pull.set_timestep(1);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    const TagInt order[] = {1, 0};
    ASSERT_TRUE(f.restore_import_order(order, 2));
    f.span(kAtom_x)[0] = 6;
    f.span(kAtom_fx)[1] = 0;
    pull.launch({ctx, f, 0, 0});
    // n = normalize(6, 6*4/5, 0) = (5,4,0)/sqrt(41).
    const double fx = 2 * (6 - 30 / std::sqrt(41.0));
    EXPECT_NEAR(pull.force()[0], fx, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], fx, 1e-12);
    const double work = pull.accumulated_work();
    f.meta.get(kEnergy) = 0;
    pull.initialize_forces({ctx, f, 0, 1, false, false});
    EXPECT_NEAR(pull.force()[0], fx, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], fx, 1e-12);
    EXPECT_EQ(pull.accumulated_work(), work);
    EXPECT_EQ(pull.next_target(), 7);
    EXPECT_EQ(f.meta.get(kEnergy), pull.last_energy());
}

TEST(FixSmdCvel, LaunchGuardsResidualAndAllowsNegativeTarget)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    select_groups(f);
    // Use a numeric target so the exact guard boundary is independent of storage precision.
    FixSmdCvel pull(2, -1, 2, 4, {0.001}, 1);
    pull.set_timestep(0.25);
    pull.build({ctx, f});
    pull.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(pull.force()[0], 0);
    EXPECT_DOUBLE_EQ(pull.last_energy(), 0.999 * 0.999);
    EXPECT_DOUBLE_EQ(pull.next_target(), -0.249);
    pull.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(pull.force()[0], 2 * (1 - 0.249));
    EXPECT_DOUBLE_EQ(pull.projected_force(), -2 * (1 - 0.249));
    pull.destroy({ctx, f});
    cpu::Context other;
    pull.set_timestep(0.25);
    pull.build({other, f});
    pull.initialize_forces({other, f, 0, 0});
    EXPECT_EQ(pull.accumulated_work(), 0);
    EXPECT_DOUBLE_EQ(pull.current_target(), 0.001);
}
