#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::md::FixWallRegion;

TEST(FixWallRegion, LaunchAddsOnlyRequestedOwnedContributions)
{
    // LAMMPS 2025-07-22 update 4, units lj, sphere 10 10 10 3.5 side in,
    // wall/region harmonic 2.5 1 2, atom (11,8,12), run 0. f_w, f_w[1:3],
    // gather_atoms f and volume times compute pressure NULL fix, rounded.
    constexpr std::array force{-2.5, 5., -5.};
    constexpr std::array virial{5. / 12, 5. / 3, 5. / 3, -5. / 6, 5. / 6, -5. / 3};
    const std::array keys{kAtom_fx, kAtom_fy, kAtom_fz};
    cpu::Context ctx;
    FixWallRegion wall({10, 10, 10}, 3.5, "in", 2.5, 2);
    for (bool forces : {false, true})
    {
        for (bool stress : {false, true})
        {
            cpu::Frame f(2);
            f.set_nlocal(1);
            f.set_nghost(1);
            f.span(kAtom_x)[0] = 11;
            f.span(kAtom_y)[0] = 8;
            f.span(kAtom_z)[0] = 12;
            f.span(kAtom_x)[1] = 18;
            for (auto key : keys)
                f.span(key)[0] = 2;
            f.meta.get(kEnergy) = 1;
            auto& w = f.meta.get(kStress);
            for (int k = 0; k < 6; ++k)
                w[k] = 3;
            wall.launch({ctx, f, 0, 0, forces, stress});
            EXPECT_DOUBLE_EQ(wall.last_energy(), 5.625);
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 6.625);
            for (int k = 0; k < 3; ++k)
            {
                EXPECT_NEAR(wall.last_reaction()[k], -force[k], 1e-10);
                EXPECT_NEAR(f.span(keys[k])[0], 2 + (forces ? force[k] : 0), 1e-10);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(w[k], 3 + (stress ? virial[k] : 0), 1e-10);
        }
    }
}

TEST(FixWallRegion, ConstructorRejectsInvalidParameters)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double value : {0., -1., inf, nan})
    {
        EXPECT_THROW(FixWallRegion({}, value, "in", 1, 1), std::invalid_argument);
        EXPECT_THROW(FixWallRegion({}, 1, "out", value, 1), std::invalid_argument);
        EXPECT_THROW(FixWallRegion({}, 1, "in", 1, value), std::invalid_argument);
    }
    EXPECT_THROW(FixWallRegion({0, nan, 0}, 1, "in", 1, 1), std::invalid_argument);
    EXPECT_THROW(FixWallRegion({0, 0, inf}, 1, "in", 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(FixWallRegion({}, 1, "both", 1, 1), std::invalid_argument);
    for (int axis : {-1, 3})
        EXPECT_THROW(FixWallRegion({}, 1, "in", 1, 1, axis), std::invalid_argument);
    for (int mask : {-1, 0})
        EXPECT_THROW(FixWallRegion({}, 1, "in", 1, 1, 0, mask), std::invalid_argument);
}

TEST(FixWallRegion, LaunchRejectsInvalidContactBeforeDepositing)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    FixWallRegion wall({}, 2, "in", 1, 1);
    auto x = f.span(kAtom_x);
    x[0] = 1.5;
    x[1] = 0;
    wall.launch({ctx, f, 0, 0, true, true});
    for (double bad : {2., 12., std::numeric_limits<double>::quiet_NaN()})
    {
        x[1] = static_cast<StorageReal>(bad);
        EXPECT_THROW(wall.launch({ctx, f, 0, 0, true, true}), std::runtime_error);
        EXPECT_EQ(f.span(kAtom_fx)[0], -1);
        EXPECT_EQ(f.meta.get(kEnergy), .25);
        EXPECT_EQ(f.meta.get(kStress)[0], .5);
        EXPECT_EQ(wall.last_energy(), .25);
        EXPECT_EQ(wall.last_reaction()[0], 1);
    }
}

TEST(FixWallRegion, LaunchReadsCurrentMembershipAndRejectsBadMasks)
{
    cpu::Context ctx;
    cpu::Frame f(2);
    FixWallRegion wall({}, 2, "out", 1, 1, 2, 6);
    auto x = f.span(kAtom_x);
    x[0] = 2.5;
    x[1] = 0;
    EXPECT_THROW(wall.launch({ctx, f, 0, 0}), std::invalid_argument);
    f.block("atoms").insert(cpu::kAtomGroupMask.key,
                            cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto mask = f.span(cpu::kAtomGroupMask);
    mask[0] = 3;
    mask[1] = -1;
    EXPECT_THROW(wall.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    mask[1] = 4;
    EXPECT_THROW(wall.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_x)[1] = 2;
    EXPECT_THROW(wall.launch({ctx, f, 0, 0}), std::runtime_error);
    mask[1] = 1;
    wall.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(wall.last_reaction()[0], -1);
    EXPECT_EQ(wall.last_energy(), .25);
    mask[0] = 0;
    wall.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(wall.last_energy(), 0);
    EXPECT_EQ(wall.last_reaction(), (std::array{0., 0., 0.}));
    EXPECT_EQ(f.span(kAtom_fx)[0], 1);
}

TEST(FixWallRegion, LaunchOmitsUndefinedInteriorNormals)
{
    cpu::Context ctx;
    cpu::Frame f(1);
    FixWallRegion sphere({}, 1, "in", 2, 3);
    sphere.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(sphere.last_energy(), 0);
    f.span(kAtom_z)[0] = 8;
    FixWallRegion cylinder({}, 1, "in", 2, 3, 2);
    cylinder.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(cylinder.last_energy(), 0);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(cylinder.last_reaction(), (std::array{0., 0., 0.}));
    f.span(kAtom_x)[0] = .5;
    cylinder.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(cylinder.last_energy(), 12.5);
    cpu::Frame empty(0);
    cylinder.launch({ctx, empty, 0, 0});
    EXPECT_EQ(cylinder.last_energy(), 0);
    EXPECT_EQ(cylinder.last_reaction(), (std::array{0., 0., 0.}));
}

TEST(FixWallRegion, LaunchRejectsMultipleRanks)
{
    cpu::Context ctx;
    ctx.mpi_size = 2;
    cpu::Frame f(1);
    FixWallRegion sphere({}, 1, "in", 2, 3);
    EXPECT_THROW(sphere.launch({ctx, f, 0, 0}), std::runtime_error);
}
} // namespace
