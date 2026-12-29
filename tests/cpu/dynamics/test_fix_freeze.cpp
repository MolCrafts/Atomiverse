/// @file tests/cpu/dynamics/test_fix_freeze.cpp
/// @brief Unit tests of `cpu::md::FixFreeze` (cpu/dynamics/fix_freeze.h): zeros
///        force / velocity and restores positions on a type set, and counts
///        its constraints.

#include <algorithm>
#include <gtest/gtest.h>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_freeze.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

cpu::Frame wall_fluid_pair()
{
    cpu::Frame f(2);
    // atom 0 = wall type 2 at origin; atom 1 = fluid type 1 nearby
    f.span(kAtom_x)[0] = 1.0;
    f.span(kAtom_y)[0] = 2.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 1.0;
    f.span(kAtom_y)[1] = 2.0;
    f.span(kAtom_z)[1] = 3.5;
    f.span(kAtom_mass)[0] = 196.9665;
    f.span(kAtom_mass)[1] = 39.948;
    f.span(kAtom_type)[0] = 2;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_vx)[0] = 0.5;
    f.span(kAtom_vy)[0] = -0.3;
    f.span(kAtom_vz)[0] = 0.1;
    f.span(kAtom_vx)[1] = 0.2;
    f.span(kAtom_vy)[1] = 0.0;
    f.span(kAtom_vz)[1] = -0.1;
    f.span(kAtom_fx)[0] = 10.0;
    f.span(kAtom_fy)[0] = 20.0;
    f.span(kAtom_fz)[0] = 30.0;
    f.span(kAtom_fx)[1] = 1.0;
    f.span(kAtom_fy)[1] = 2.0;
    f.span(kAtom_fz)[1] = 3.0;
    f.box = cpu::Box::cubic(10.0);
    return f;
}

} // namespace

TEST(FixFreeze, BuildZerosFrozenVelocityAndForce)
{
    auto f = wall_fluid_pair();
    cpu::md::FixFreeze freeze(/*type_id=*/2);
    cpu::Context ctx;
    freeze.build({ctx, f});

    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vy)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vz)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[0], 0.0);
    // Fluid untouched at build for force; velocity left for InitVelocity path
    // (we only zero frozen type).
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 1.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[1], 0.2);
}

TEST(FixFreeze, LaunchPostForceZerosForceOnlyOnType)
{
    auto f = wall_fluid_pair();
    cpu::md::FixFreeze freeze(2);
    cpu::Context ctx;
    freeze.build({ctx, f});
    f.span(kAtom_fx)[0] = 99.0;
    f.span(kAtom_fy)[0] = 88.0;
    f.span(kAtom_fz)[0] = 77.0;
    f.span(kAtom_fx)[1] = 5.0;
    freeze.launch({ctx, f, ATV::slot_of(md::Phase::post_force), 0});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[0], 0.0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 5.0);
}

TEST(FixFreeze, LaunchPostIntegrateRestoresByTagAfterPermutation)
{
    cpu::Frame f(3);
    constexpr TagInt tags[] = {41, 7, 93};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = tags[i];
        f.span(kAtom_type)[i] = i == 1 ? 1 : 2;
        f.span(kAtom_x)[i] = 1 + i;
        f.span(kAtom_y)[i] = 4 + i;
        f.span(kAtom_z)[i] = 7 + i;
    }
    cpu::md::FixFreeze freeze(2);
    cpu::Context ctx;
    freeze.build({ctx, f});
    constexpr TagInt reordered[] = {93, 41, 7};
    ASSERT_TRUE(f.restore_import_order(reordered, 3));
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        std::fill_n(f.span(key).data(), 3, 0.25);
    freeze.launch({ctx, f, slot_of(md::Phase::post_integrate), 0});
    for (int i = 0; i < 2; ++i)
    {
        int original = i == 0 ? 2 : 0;
        EXPECT_EQ(f.span(kAtom_x)[i], 1 + original);
        EXPECT_EQ(f.span(kAtom_y)[i], 4 + original);
        EXPECT_EQ(f.span(kAtom_z)[i], 7 + original);
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            EXPECT_EQ(f.span(key)[i], 0);
    }
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
        EXPECT_EQ(f.span(key)[2], 0.25);
}

TEST(FixFreeze, LaunchFinalIntegrateClearsOnlyFrozenVelocity)
{
    auto f = wall_fluid_pair();
    cpu::Context ctx;
    cpu::md::FixFreeze freeze(2);
    freeze.build({ctx, f});
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
        std::fill_n(f.span(key).data(), 2, 0.75);
    freeze.launch({ctx, f, slot_of(md::Phase::final_integrate), 0});
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        EXPECT_EQ(f.span(key)[0], 0);
        EXPECT_EQ(f.span(key)[1], 0.75);
    }
}

TEST(FixFreeze, InitializeForcesProjectsInitialWallForce)
{
    auto f = wall_fluid_pair();
    cpu::Context ctx;
    cpu::md::FixFreeze freeze(2);
    freeze.build({ctx, f});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(key).data(), 2, 5);
    freeze.initialize_forces({ctx, f, slot_of(md::Phase::post_force), 0});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        EXPECT_EQ(f.span(key)[0], 0);
        EXPECT_EQ(f.span(key)[1], 5);
    }
}

TEST(FixFreeze, DefaultBindingsProjectAfterThermostats)
{
    const auto bindings = cpu::md::FixFreeze(2).default_bindings();
    ASSERT_EQ(bindings.size(), 3u);
    const auto langevin = cpu::md::FixLangevin(1, 1, 1, .002, 42).default_bindings();
    const auto nh = cpu::md::NoseHoover(1, 1, .002).default_bindings();
    for (const auto expected : {make_binding(md::Phase::post_force, 1000), make_binding(md::Phase::post_integrate, 0),
                                make_binding(md::Phase::final_integrate, 200)})
    {
        const auto it = std::ranges::find_if(
            bindings, [&](auto b) { return b.kind == expected.kind && b.phase == expected.phase; });
        ASSERT_NE(it, bindings.end());
        EXPECT_EQ(it->order, expected.order);
        for (auto b : langevin)
        {
            if (b.phase == it->phase)
            {
                EXPECT_LT(b.order, it->order);
            }
        }
        for (auto b : nh)
        {
            if (b.phase == it->phase)
            {
                EXPECT_LT(b.order, it->order);
            }
        }
    }
}

TEST(FixFreeze, NConstraintsIsThreePerFrozenAtom)
{
    auto f = wall_fluid_pair();
    cpu::md::FixFreeze freeze(2);
    cpu::Context ctx;
    EXPECT_EQ(freeze.n_constraints(ctx, f), 3);
    f.span(kAtom_type)[1] = 2;
    EXPECT_EQ(freeze.n_constraints(ctx, f), 6);
    EXPECT_EQ(cpu::md::FixFreeze(9).n_constraints(ctx, f), 0);
}

TEST(FixFreeze, CountConstraintsByTypeAttributesToFrozenType)
{
    auto f = wall_fluid_pair();
    cpu::md::FixFreeze freeze(2);
    cpu::Context ctx;
    std::vector<BigInt> by_type;
    freeze.count_constraints_by_type(ctx, f, by_type);
    ASSERT_EQ(by_type.size(), 3u);
    EXPECT_EQ(by_type[2], 3);
    EXPECT_EQ(by_type[1], 0);
    cpu::md::FixFreeze(9).count_constraints_by_type(ctx, f, by_type);
    EXPECT_EQ(by_type, (std::vector<BigInt>{0, 0, 3}));
}
