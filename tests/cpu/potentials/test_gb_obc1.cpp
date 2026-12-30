#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/gb_obc1.h"
#include "gb_obc_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::GbObc1;

TEST(GbObc1, ConstructorRejectsInvalidTablesAndSettings)
{
    atv_test::checkConstructorRejectsInvalidTablesAndSettings<GbObc1>();
}
TEST(GbObc1, BuildRejectsNonpositiveOffsetRadius) { atv_test::checkBuildRejectsNonpositiveOffsetRadius<GbObc1>(); }
TEST(GbObc1, LaunchRefreshesChargeAndAddsIsolatedSelfEnergy)
{
    atv_test::checkLaunchRefreshesChargeAndAddsIsolatedSelfEnergy<GbObc1>();
}
TEST(GbObc1, LaunchScreensIsolatedIonAtEqualDielectrics)
{
    atv_test::checkLaunchScreensIsolatedIonAtEqualDielectrics<GbObc1>();
}
TEST(GbObc1, LaunchRejectsInvalidParticleData) { atv_test::checkLaunchRejectsInvalidParticleData<GbObc1>(); }
TEST(GbObc1, LaunchRejectsPeriodicCutoffBeyondHalfWidth)
{
    atv_test::checkLaunchRejectsPeriodicCutoffBeyondHalfWidth<GbObc1>();
}
TEST(GbObc1, LaunchDifferentiatesNeutralScreeningAcrossContainmentAndOverlap)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 1;
    GbObc1 gb({1.09, 3.09}, {1, 1});
    f.span(kAtom_type)[1] = 1;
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
        return gb.ace_energy() + gb.polar_energy();
    };
    for (double r : {1., 2.5})
    {
        const double h = 1e-5;
        const double plus = energy(r + h);
        const double minus = energy(r - h);
        energy(r);
        EXPECT_GT(gb.born_radii()[0], 1);
        EXPECT_NEAR(f.span(kAtom_fx)[0], (plus - minus) / (2 * h), 1e-7);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -f.span(kAtom_fx)[0]);
        EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], r * f.span(kAtom_fx)[1]);
    }
    energy(1);
    // a=1, b=3, r=1. The lower limit is 2, with no extra 1/a-1/2.
    const double psi = 0.125 + (1.5 + 2 * std::log(0.5)) / 8;
    EXPECT_NEAR(gb.born_radii()[0], 1 / (1 - std::tanh(0.8 * psi + 2.909125 * psi * psi * psi) / 1.09), 1e-14);
}

TEST(GbObc1, LaunchExcludesPairAtCutoff)
{
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::PairList list;
    list.inum = list.total_pairs = 1;
    list.ilist = {0};
    list.firstneigh = {0};
    list.numneigh = {1};
    list.neighbors = {1};
    list.cutoff = 6;
    ctx.md.pair_list = &list;
    cpu::Frame f(2);
    f.span(kAtom_x)[1] = 5;
    GbObc1 gb({1.09}, {1}, GbObc1::Mode::CutoffNonPeriodic, 5);
    gb.build({ctx, f});
    gb.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
}
TEST(GbObc1, LaunchKeepsTheSoluteWholeInASmallCell) { atv_test::checkLaunchKeepsTheSoluteWholeInASmallCell<GbObc1>(); }
