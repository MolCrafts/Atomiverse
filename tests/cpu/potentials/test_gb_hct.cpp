#include "atomiverse/cpu/potentials/gb_hct.h"
#include "gb_obc_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::GbHct;

TEST(GbHct, ConstructorRejectsInvalidTablesAndSettings)
{
    atv_test::checkConstructorRejectsInvalidTablesAndSettings<GbHct>();
    EXPECT_THROW(GbHct({1}, {1}, GbHct::Mode::NoCutoff, 0), std::invalid_argument);
    EXPECT_THROW(GbHct({1}, {1}, GbHct::Mode::NoCutoff, std::nullopt, 0), std::invalid_argument);
    EXPECT_THROW(GbHct({1}, {1}, static_cast<GbHct::Mode>(3), 5), std::invalid_argument);
}

TEST(GbHct, CutoffDistinguishesAbsenceFromNeighborRange)
{
    const GbHct whole({1}, {1});
    EXPECT_EQ(whole.cutoff(), std::nullopt);
    EXPECT_EQ(whole.neighbor_cutoff(), 0);
    for (auto mode : {GbHct::Mode::CutoffNonPeriodic, GbHct::Mode::CutoffPeriodic})
    {
        const GbHct finite({1}, {1}, mode, 5);
        EXPECT_EQ(finite.cutoff(), 5);
        EXPECT_EQ(finite.neighbor_cutoff(), 5);
    }
}

TEST(GbHct, BuildRejectsNonpositiveOffsetRadius) { atv_test::checkBuildRejectsNonpositiveOffsetRadius<GbHct>(); }

TEST(GbHct, LaunchRejectsPeriodicCutoffBeyondHalfWidth)
{
    atv_test::checkLaunchRejectsPeriodicCutoffBeyondHalfWidth<GbHct>();
}

TEST(GbHct, LaunchKeepsTheSoluteWholeInASmallCell) { atv_test::checkLaunchKeepsTheSoluteWholeInASmallCell<GbHct>(); }

TEST(GbHct, LaunchAddsIsolatedSelfAndSurfaceEnergies)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_charge)[0] = 1;
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    GbHct gb({1.09}, {1}, GbHct::Mode::NoCutoff, std::nullopt, 1, 2);
    gb.build({ctx, f});
    f.meta.get(kEnergy) = 3;
    gb.launch({ctx, f, 0, 0});
    // I = 0 gives B = a = 1 Å. The ACE probe surface has radius 0.249 nm.
    const double polar = -ctx.units.coulomb_constant() / 4;
    const double ace = 28.3919551 * 0.249 * 0.249 * std::pow(1.09, 6) / 4.184;
    EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1);
    EXPECT_NEAR(gb.polar_energy(), polar, 1e-12);
    EXPECT_NEAR(gb.ace_energy(), ace, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergy), 3 + polar + ace, 1e-12);
}

TEST(GbHct, LaunchDifferentiatesTheMovingLowerLimitOnANeutralScreen)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 0.5;
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    GbHct gb({1.09, 2.09}, {1, 1}, GbHct::Mode::NoCutoff, std::nullopt, 1, 2, 0);
    gb.build({ctx, f});
    gb.launch({ctx, f, 0, 0});
    // HCT with a=1, b=2, r=1/2 Å has limits 3/2 and 5/2. Only atom 0
    // is screened. T = 2/5 + log(3/5)/2 and -dT/dr = 4/25 + log(3/5).
    const double force = ctx.units.coulomb_constant() * (0.16 + std::log(0.6)) / 4;
    EXPECT_NEAR(gb.born_radii()[0], 1 / (0.6 - std::log(0.6) / 2), 1e-14);
    EXPECT_DOUBLE_EQ(gb.born_radii()[1], 2);
    EXPECT_NEAR(f.span(kAtom_fx)[1], force, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -force, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[0], 0.5 * force, 1e-12);
}

TEST(GbHct, LaunchRejectsNonpositiveInverseRadiusBeforeForces)
{
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(20);
    for (int i = 1; i < 4; ++i)
    {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 1;
    }
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_y)[2] = 1;
    f.span(kAtom_z)[3] = 1;
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    // Three spheres with b=2 at r=1 screen a=1 by 3(2/3 - log(3)/4) > 1.
    GbHct gb({1.09, 2.09}, {1, 1});
    gb.build({ctx, f});
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 0);
}

TEST(GbHct, LaunchRejectsInvalidParticleData)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 3;
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    GbHct gb({1.5}, {0.8});
    gb.build({ctx, f});
    const cpu::LaunchContext launch{ctx, f, 0, 0};
    f.span(kAtom_type)[1] = 1;
    EXPECT_THROW(gb.launch(launch), std::invalid_argument);
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_charge)[1] = std::numeric_limits<StorageReal>::infinity();
    EXPECT_THROW(gb.launch(launch), std::invalid_argument);
    f.span(kAtom_charge)[1] = 0;
    f.span(kAtom_x)[1] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(gb.launch(launch), std::invalid_argument);
    f.span(kAtom_x)[1] = 0;
    EXPECT_THROW(gb.launch(launch), std::invalid_argument);
}

TEST(GbHct, LaunchRejectsPeriodicCutoffOnAnOpenAxis)
{
    cpu::Frame f(1);
    f.box = cpu::Box(Mat3::cubic(20), {true, true, false});
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    GbHct gb({1.5}, {0.8}, GbHct::Mode::CutoffPeriodic, 5);
    gb.build({ctx, f});
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}
