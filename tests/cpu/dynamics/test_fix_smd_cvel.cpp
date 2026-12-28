#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_smd_cvel.h"
#include "atomiverse/cpu/frame/frame.h"

#include <gtest/gtest.h>
#include <limits>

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
