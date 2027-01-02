/// @file tests/cpu/observe/test_potential_profile.cpp
/// @brief Unit tests of `cpu::PotentialProfile`
///        (cpu/observe/potential_profile.h): planar Poisson mid-gap E and Ψ(z).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/potential_profile.h"

using namespace ATV;
using cpu::PotentialProfile;

namespace
{

/// Two-sheet parallel plate: +Q at z=5.5, −Q at z=14.5; box 10×10×20.
cpu::Frame two_sheet_plate(double Q = 1.0)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 5.0;
    f.span(kAtom_y)[0] = 5.0;
    f.span(kAtom_z)[0] = 5.5;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_charge)[0] = Q;
    f.span(kAtom_mass)[0] = 12.0;
    f.span(kAtom_tag)[0] = 1;

    f.span(kAtom_x)[1] = 5.0;
    f.span(kAtom_y)[1] = 5.0;
    f.span(kAtom_z)[1] = 14.5;
    f.span(kAtom_type)[1] = 2;
    f.span(kAtom_charge)[1] = -Q;
    f.span(kAtom_mass)[1] = 12.0;
    f.span(kAtom_tag)[1] = 2;

    f.box = cpu::Box::orthorhombic(10.0, 10.0, 20.0);
    return f;
}

} // namespace

TEST(PotentialProfile, LaunchSolvesParallelPlateFieldAndPotentialDrop)
{
    // Closed form: σ = 0.01 e/Å², E = 4π ke σ
    constexpr double ke = units::UnitSystem::lj().coulomb_constant();
    constexpr double four_pi_ke = 4.0 * units::pi * ke;
    constexpr double A = 100.0;
    constexpr double sigma = 1.0 / A;
    const double E_gap = four_pi_ke * sigma;
    // Discrete right-edge Ψ with n=20, dz=1, sheets in bins 5 and 14:
    // ΔΨ = E_gap * 9.0 (center-to-center separation)
    const double psi_drop = -E_gap * 9.0;

    auto frame = two_sheet_plate(1.0);
    PotentialProfile obs(/*n_bins=*/20, /*z_min=*/0.0, /*z_max=*/20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    obs.launch(lc);

    EXPECT_EQ(obs.n_bins(), 20);
    EXPECT_NEAR(obs.dz(), 1.0, 1e-15);

    // Mid-gap bin 9 (z=9.5): continuum field
    EXPECT_NEAR(obs.field()[9], E_gap, 1e-12);
    // Outside left / right vacuum
    EXPECT_NEAR(obs.field()[0], 0.0, 1e-12);
    EXPECT_NEAR(obs.field()[19], 0.0, 1e-12);

    // Potential: left vacuum zero-ish, right vacuum = psi_drop
    EXPECT_NEAR(obs.psi()[0], 0.0, 1e-12);
    EXPECT_NEAR(obs.psi()[19], psi_drop, 1e-12);
    EXPECT_NEAR(obs.potential_drop(), psi_drop, 1e-12);
    EXPECT_NEAR(frame.meta.get(kPotentialDrop), psi_drop, 1e-12);

    // Charge density in electrode bins
    EXPECT_NEAR(obs.rho()[5], sigma / obs.dz(), 1e-12);
    EXPECT_NEAR(obs.rho()[14], -sigma / obs.dz(), 1e-12);
}

TEST(PotentialProfile, ZCenterOffsetsFromLeftEdgeByHalfABin)
{
    const PotentialProfile profile(4, -3.0, 5.0);
    EXPECT_DOUBLE_EQ(profile.z_center(0), -2.0);
    EXPECT_DOUBLE_EQ(profile.z_center(3), 4.0);
}

TEST(PotentialProfile, ConstructorRejectsInvalidBinsAndWindows)
{
    EXPECT_THROW(PotentialProfile(0, 0.0, 10.0), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(-1, 0.0, 10.0), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(10, 5.0, 5.0), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(10, 5.0, 4.0), std::invalid_argument);
    using Limits = std::numeric_limits<double>;
    EXPECT_THROW(PotentialProfile(10, -Limits::infinity(), 0.0), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(10, 0.0, Limits::infinity()), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(10, -Limits::max(), Limits::max()), std::invalid_argument);
    EXPECT_THROW(PotentialProfile(10, 0.0, Limits::denorm_min()), std::invalid_argument);
}

TEST(PotentialProfile, LaunchRejectsMissingBoxBeforePublishingDrop)
{
    auto frame = two_sheet_plate();
    frame.box = cpu::Box{};
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    EXPECT_THROW(obs.launch(lc), std::invalid_argument);
    EXPECT_FALSE(frame.meta.contains(kPotentialDrop.key));
}

TEST(PotentialProfile, LaunchGivesZeroProfileWhenNoChargeInWindow)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 50.0; // outside window
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(10.0);

    PotentialProfile obs(10, 0.0, 10.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, f, 0, 0};
    obs.launch(lc);
    for (double e : obs.field())
        EXPECT_NEAR(e, 0.0, 1e-15);
    for (double p : obs.psi())
        EXPECT_NEAR(p, 0.0, 1e-15);
    EXPECT_NEAR(obs.potential_drop(), 0.0, 1e-15);
}

TEST(PotentialProfile, LaunchRejectsTiltedCellBeforePublishingDrop)
{
    auto frame = two_sheet_plate();
    auto cell = Mat3::diagonal(10.0, 10.0, 20.0);
    cell(0, 2) = 1.0;
    frame.box.set_cell(cell);
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    EXPECT_THROW(obs.launch(lc), std::invalid_argument);
    EXPECT_FALSE(frame.meta.contains(kPotentialDrop.key));
}

TEST(PotentialProfile, LaunchPreservesLastSampleOnNonfiniteZ)
{
    auto frame = two_sheet_plate();
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    obs.launch(lc);
    const auto rho = obs.rho();
    const auto field = obs.field();
    const auto psi = obs.psi();
    const double drop = obs.potential_drop();
    frame.span(kAtom_z)[0] = 2.0;
    using Limits = std::numeric_limits<StorageReal>;
    for (const auto z : {Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity()})
    {
        frame.span(kAtom_z)[1] = z;
        EXPECT_THROW(obs.launch(lc), std::invalid_argument);
        EXPECT_EQ(obs.rho(), rho);
        EXPECT_EQ(obs.field(), field);
        EXPECT_EQ(obs.psi(), psi);
        EXPECT_EQ(obs.potential_drop(), drop);
        EXPECT_EQ(frame.meta.get(kPotentialDrop), drop);
    }
}

TEST(PotentialProfile, LaunchRejectsUnrepresentableBinVolume)
{
    auto frame = two_sheet_plate();
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    // The area is finite. The product overflows, rounds to zero, or has an infinite reciprocal.
    for (const double dz : {1e308, 1e-200, 1e-109})
    {
        frame.box = cpu::Box::orthorhombic(dz > 1 ? 10.0 : 1e-200, 1.0, 20.0);
        PotentialProfile obs(1, 0.0, dz);
        EXPECT_THROW(obs.launch(lc), std::invalid_argument);
        EXPECT_FALSE(frame.meta.contains(kPotentialDrop.key));
        EXPECT_EQ(obs.rho()[0], 0.0);
    }
}

TEST(PotentialProfile, LaunchUsesHalfOpenWindow)
{
    auto frame = two_sheet_plate();
    PotentialProfile obs(9, 5.5, 14.5);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    obs.launch(lc);
    EXPECT_DOUBLE_EQ(obs.rho().front(), 0.01);
    EXPECT_DOUBLE_EQ(obs.rho().back(), 0.0);
}

TEST(PotentialProfile, LaunchMatchesPlanarPoissonInMetalUnits)
{
    auto frame = two_sheet_plate();
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    obs.launch(lc);

    // Gauss's law for 1 e per 100 Å², using the SI Coulomb constant and elementary charge.
    constexpr double gap = 4 * units::pi * 8.9875517923e9 * 1.602176634e-19 / 1e-18 * 1e-10; // V/Å
    const auto tolerance = [](double value) { return std::max(1e-12, 1e-10 * std::abs(value)); };
    // Each 1 Å slab ramps E linearly. At its center the triangular area
    // under the ramp is gap / 8 times 1 Å. The vacuum on the left fixes the gauge.
    constexpr std::array<double, 20> field = {0, 0, 0, 0, 0, 0.5, 1, 1, 1, 1, 1, 1, 1, 1, 0.5, 0, 0, 0, 0, 0};
    constexpr std::array<double, 20> distance = {0, 0, 0, 0, 0, 0.125, 1, 2, 3, 4, 5, 6, 7, 8, 8.875, 9, 9, 9, 9, 9};
    for (std::size_t i = 0; i < field.size(); ++i)
    {
        EXPECT_NEAR(obs.field()[i], gap * field[i], tolerance(gap * field[i])) << i;
        EXPECT_NEAR(obs.psi()[i], -gap * distance[i], tolerance(-gap * distance[i])) << i;
    }
    EXPECT_NEAR(obs.potential_drop(), -9 * gap, tolerance(-9 * gap));
    EXPECT_NEAR(frame.meta.get(kPotentialDrop), -9 * gap, tolerance(-9 * gap));
}

TEST(PotentialProfile, LaunchRejectsOverflowAfterFiniteNormalization)
{
    auto frame = two_sheet_plate();
    frame.box = cpu::Box::orthorhombic(1e-154, 1e-154, 20.0);
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    // One charge gives a finite density of 1e308, but the field overflows.
    EXPECT_THROW(obs.launch(lc), std::invalid_argument);
    EXPECT_FALSE(frame.meta.contains(kPotentialDrop.key));
    EXPECT_EQ(obs.rho()[5], 0.0);
    EXPECT_EQ(obs.field()[5], 0.0);
    EXPECT_EQ(obs.psi()[5], 0.0);
}

TEST(PotentialProfile, LaunchDistinguishesUnsetChargeFromExplicitZeros)
{
    auto frame = two_sheet_plate(0.0);
    frame.block("atoms").mark_unset("charge");
    PotentialProfile obs(20, 0.0, 20.0);
    cpu::Context ctx;
    cpu::LaunchContext lc{ctx, frame, 0, 0};
    EXPECT_THROW(obs.launch(lc), std::invalid_argument);
    EXPECT_FALSE(frame.meta.contains(kPotentialDrop.key));
    frame.span(kAtom_charge)[0] = 0.0;
    frame.span(kAtom_charge)[1] = 0.0;
    obs.launch(lc);
    EXPECT_EQ(frame.meta.get(kPotentialDrop), 0.0);
}
