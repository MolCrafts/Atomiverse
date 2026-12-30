/// @file tests/cpu/dynamics/test_fix_addforce.cpp
/// @brief Unit tests of `cpu::md::FixAddForce` (cpu/dynamics/fix_addforce.h):
///        one `launch()` adds a constant F, U = -F·r^u, with a type filter.
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/frame/frame.h"

#include "force_revision_helpers.h"

using namespace ATV;

namespace
{

cpu::Frame two_atoms()
{
    // Atom 0 type=1 (pulled); atom 1 type=2 (background).
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 10.0;
    f.span(kAtom_y)[0] = 10.0;
    f.span(kAtom_z)[0] = 5.0;
    f.span(kAtom_x)[1] = 10.0;
    f.span(kAtom_y)[1] = 10.0;
    f.span(kAtom_z)[1] = 15.0;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 39.948;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = 0.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0.0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0.0;
    return f;
}

} // namespace

TEST(FixAddForce, LaunchAddsForceOnlyToMatchingType)
{
    auto f = two_atoms();
    const double Fz = 0.05;
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.0, 0.0, Fz, /*type_id=*/1);
    pull.launch({ctx, f, /*stage=*/0, /*step=*/0});

    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fy)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[0], Fz, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fy)[1], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[1], 0.0, 1e-15);
}

TEST(FixAddForce, LaunchEnergyIsMinusFDotR)
{
    auto f = two_atoms();
    // U = -Fz * z_ion = -0.05 * 5.0 = -0.25
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.0, 0.0, 0.05, 1);
    pull.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), -0.25, 1e-15);
    EXPECT_NEAR(pull.last_energy(), -0.25, 1e-15);
}

TEST(FixAddForce, LaunchEnergyUsesUnwrappedPosition)
{
    auto f = two_atoms();
    // Atom 0: image_z = +1 → zu = 5 + 20 = 25
    f.span(kAtom_image)(0, 2) = static_cast<ATV::ImageInt>(1);
    // U = -0.05 * 25 = -1.25
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.0, 0.0, 0.05, 1);
    pull.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), -1.25, 1e-12);
}

TEST(FixAddForce, LaunchSkipsForceWhenForcesNotRequested)
{
    auto f = two_atoms();
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.0, 0.0, 0.05, 1);
    cpu::LaunchContext lc{ctx, f, 0, 0};
    lc.forces_requested = false;
    pull.launch(lc);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.meta.get(kEnergy), -0.25, 1e-15);
}

TEST(FixAddForce, LaunchIsNoOpForAbsentType)
{
    auto f = two_atoms();
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.0, 0.0, 0.05, /*type_id=*/99, true);
    pull.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.span(kAtom_fz)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[1], 0.0, 1e-15);
    EXPECT_NEAR(f.meta.get(kEnergy), 0.0, 1e-15);
    EXPECT_EQ(f.meta.get(kStress), MetaF64x6{});
}

TEST(FixAddForce, LaunchAccumulatesIntoExistingForceAndEnergy)
{
    auto f = two_atoms();
    f.span(kAtom_fx)[0] = 1;
    f.span(kAtom_fy)[0] = 2;
    f.span(kAtom_fz)[0] = 3;
    f.meta.get(kEnergy) = 7;
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1);
    pull.launch({ctx, f, 0, 0});

    EXPECT_EQ(f.span(kAtom_fx)[0], 1.5);
    EXPECT_EQ(f.span(kAtom_fy)[0], 1.75);
    EXPECT_EQ(f.span(kAtom_fz)[0], 3.125);
    EXPECT_EQ(pull.last_energy(), -3.125);
    EXPECT_EQ(f.meta.get(kEnergy), 3.875);
}

TEST(FixAddForce, LaunchPreservesInteractionVirial)
{
    auto f = two_atoms();
    f.meta.get(kStress) = {1, 2, 3, -4, -5, -6};
    const auto before = f.meta.get(kStress);
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1);
    pull.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kStress), before);
}

TEST(FixAddForce, LaunchUsesSignedImagesInTiltedBox)
{
    auto f = two_atoms();
    Mat3 cell = Mat3::diagonal(20, 18, 16);
    cell(0, 1) = 3;
    cell(0, 2) = -2;
    cell(1, 2) = 1.5;
    f.box = cpu::Box(cell);
    f.span(kAtom_image)(0, 0) = -1;
    f.span(kAtom_image)(0, 1) = 2;
    f.span(kAtom_image)(0, 2) = -1;
    // R = (10,10,5) + H(-1,2,-1) = (-2,44.5,-11), U = -F dot R.
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1);
    EXPECT_FALSE(pull.virial());
    pull.launch({ctx, f, 0, 0});
    EXPECT_EQ(pull.last_energy(), 13.5);
    EXPECT_EQ(f.meta.get(kStress), MetaF64x6{});
}

TEST(FixAddForce, LaunchCancelsOppositeLargeImageOffsets)
{
    auto f = two_atoms();
    f.span(kAtom_type)[1] = 1;
    Mat3 cell = Mat3::diagonal(20, 18, 16);
    cell(0, 1) = 3;
    cell(1, 2) = -2;
    f.box = cpu::Box(cell);
    f.span(kAtom_image)(0, 1) = 100000;
    f.span(kAtom_image)(1, 1) = -100000;
    cpu::Context ctx;
    // The lattice shifts cancel exactly, leaving sum R = (20,20,20).
    for (const bool enabled : {false, true})
    {
        cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1, enabled);
        pull.launch({ctx, f, 0, 0});
        EXPECT_EQ(pull.last_energy(), -7.5);
        const MetaF64x6 expected{10, -5, 2.5, 10, 10, -5};
        EXPECT_EQ(f.meta.get(kStress), enabled ? expected : MetaF64x6{});
    }
}

TEST(FixAddForce, LaunchAddsForceFirstVirialToExistingStress)
{
    auto f = two_atoms();
    f.meta.get(kStress) = {1, 2, 3, -4, -5, -6};
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1, true);
    EXPECT_TRUE(pull.virial());
    pull.launch({ctx, f, 0, 0});
    // Only the first atom contributes F (x) (10,10,5).
    EXPECT_EQ(f.meta.get(kStress), (MetaF64x6{6, -0.5, 3.625, 1, -2.5, -7.25}));
}

TEST(FixAddForce, LaunchSkipsUnrequestedStress)
{
    auto f = two_atoms();
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1, true);
    cpu::LaunchContext lc{ctx, f, 0, 0};
    lc.stress_requested = false;
    pull.launch(lc);
    EXPECT_EQ(f.meta.get(kStress), MetaF64x6{});
    EXPECT_EQ(f.span(kAtom_fx)[0], 0.5);
    EXPECT_EQ(pull.last_energy(), -3.125);
}

TEST(FixAddForce, LaunchPreservesEnergyAndVirialAcrossEquivalentImages)
{
    auto f = two_atoms();
    Mat3 cell = Mat3::diagonal(20, 18, 16);
    cell(1, 0) = 3;
    cell(2, 0) = -2;
    cell(2, 1) = 1;
    f.box = cpu::Box(cell);
    f.span(kAtom_image)(0, 0) = 1;
    // R = (30,13,3), then use r' = r - H(1,-1,0), n' = n + (1,-1,0).
    cpu::Context ctx;
    cpu::md::FixAddForce pull(0.5, -0.25, 0.125, 1, true);
    cpu::LaunchContext lc{ctx, f, 0, 0};
    lc.forces_requested = false;
    for (int k = 0; k <= 1; ++k)
    {
        f.span(kAtom_x)[0] = 10 - 20 * k;
        f.span(kAtom_y)[0] = 10 + 15 * k;
        f.span(kAtom_z)[0] = 5 + 3 * k;
        f.span(kAtom_image)(0, 0) = 1 + k;
        f.span(kAtom_image)(0, 1) = -k;
        f.meta.get(kStress) = {};
        pull.launch(lc);
        EXPECT_EQ(pull.last_energy(), -12.125);
        EXPECT_EQ(f.meta.get(kStress), (MetaF64x6{15, -3.25, 0.375, 6.5, 1.5, -0.75}));
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_EQ(f.span(kAtom_image)(0, 0), 1 + k);
        EXPECT_EQ(f.span(kAtom_y)[0], 10 + 15 * k);
    }
}

TEST(FixAddForce, ForceRevisionTracksComponents)
{
    cpu::md::FixAddForce fix{1, 2, 3, 1};
    atv_test::check_force_revision(fix, {1, 2, 3}, [](auto& f, double x, double y, double z) { f.set_force(x, y, z); });
}

TEST(FixAddForce, SetForceRejectsNonfiniteComponents)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    cpu::md::FixAddForce fix{1, 2, 3, 1};
    EXPECT_THROW(fix.set_force(nan, 0, 0), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixAddForce(0, 0, nan, 1), std::invalid_argument);
    EXPECT_EQ(fix.Fx(), 1);
}
