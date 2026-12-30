#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "gb_obc_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::GbObc2;

TEST(GbObc2, ConstructorRejectsInvalidTablesAndSettings)
{
    atv_test::checkConstructorRejectsInvalidTablesAndSettings<GbObc2>();
}
TEST(GbObc2, BuildRejectsNonpositiveOffsetRadius) { atv_test::checkBuildRejectsNonpositiveOffsetRadius<GbObc2>(); }
TEST(GbObc2, LaunchRefreshesChargeAndAddsIsolatedSelfEnergy)
{
    atv_test::checkLaunchRefreshesChargeAndAddsIsolatedSelfEnergy<GbObc2>();
}
TEST(GbObc2, LaunchScreensIsolatedIonAtEqualDielectrics)
{
    atv_test::checkLaunchScreensIsolatedIonAtEqualDielectrics<GbObc2>();
}
TEST(GbObc2, LaunchRejectsInvalidParticleData) { atv_test::checkLaunchRejectsInvalidParticleData<GbObc2>(); }
TEST(GbObc2, LaunchRejectsPeriodicCutoffBeyondHalfWidth)
{
    atv_test::checkLaunchRejectsPeriodicCutoffBeyondHalfWidth<GbObc2>();
}
TEST(GbObc2, LaunchIncludesContainedSphereAndAceChain)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 2;
    GbObc2 gb({1.09, 3.09}, {1, 1}, GbObc2::Mode::NoCutoff, 0, 1, 1);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_charge)[0] = 1;
    ATV::test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    gb.build({ctx, f});
    auto energy = [&](double x) {
        f.span(kAtom_x)[1] = x;
        f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
        f.meta.get(kStress) = {};
        gb.launch({ctx, f, 0, 0});
        return gb.ace_energy();
    };
    const double h = 1e-5;
    const double derivative = (energy(2 + h) - energy(2 - h)) / (2 * h);
    energy(2);
    EXPECT_DOUBLE_EQ(gb.polar_energy(), 0);
    EXPECT_GT(gb.born_radii()[0], 1);
    EXPECT_DOUBLE_EQ(gb.born_radii()[1], 3);
    EXPECT_NEAR(f.span(kAtom_fx)[0], derivative, 1e-9);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -f.span(kAtom_fx)[0]);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], f.span(kAtom_fx)[1]);
}
TEST(GbObc2, LaunchKeepsTheSoluteWholeInASmallCell) { atv_test::checkLaunchKeepsTheSoluteWholeInASmallCell<GbObc2>(); }
