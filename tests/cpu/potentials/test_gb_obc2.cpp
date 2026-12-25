#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/gb_obc2.h"
#include <gtest/gtest.h>
#include <limits>

using namespace ATV;
using cpu::GbObc2;

TEST(GbObc2, ConstructorRejectsInvalidTablesAndSettings) {
    EXPECT_THROW(GbObc2({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(GbObc2({1}, {0}), std::invalid_argument);
    EXPECT_THROW(GbObc2({std::numeric_limits<double>::infinity()}, {1}),
                 std::invalid_argument);
    EXPECT_THROW(GbObc2({1}, {1}, GbObc2::Mode::CutoffPeriodic),
                 std::invalid_argument);
    EXPECT_THROW(GbObc2({1}, {1}, GbObc2::Mode::NoCutoff, 0, 0),
                 std::invalid_argument);
}

TEST(GbObc2, BuildRejectsNonpositiveOffsetRadius) {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(1);
    GbObc2 gb({0.08}, {1});
    EXPECT_THROW(gb.build({ctx, f}), std::invalid_argument);
}

TEST(GbObc2, LaunchRefreshesChargeAndAddsIsolatedSelfEnergy) {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(1);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 42;
    GbObc2 gb({1.29}, {1}, GbObc2::Mode::NoCutoff, 0, 1, 2, 0);
    gb.build({ctx, f});
    f.meta.get(kEnergy) = 3;
    for (double q : {0., 1.}) {
        f.span(kAtom_charge)[0] = q;
        gb.launch({ctx, f, 0, 0});
        EXPECT_EQ(gb.radius_tags()[0], 42);
        EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1.2);
        EXPECT_DOUBLE_EQ(gb.ace_energy(), 0);
        EXPECT_NEAR(f.meta.get(kEnergy),
                    3 - ctx.units.coulomb_constant() * q * q / 4.8, 1e-12);
    }
}

TEST(GbObc2, LaunchIncludesContainedSphereAndAceChain) {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(2);
    GbObc2 gb({1.09, 3.09}, {1, 1}, GbObc2::Mode::NoCutoff, 0, 1, 1);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[0] = 1;
    f.span(kAtom_charge)[0] = 1;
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

TEST(GbObc2, LaunchRejectsInvalidParticleData) {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(2);
    GbObc2 gb({1.5}, {0.9});
    gb.build({ctx, f});
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[1] = 2;
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = f.span(kAtom_x)[0];
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}

TEST(GbObc2, LaunchRejectsPeriodicCutoffBeyondHalfWidth) {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::md::PairList list;
    ctx.md.pair_list = &list;
    cpu::Frame f(1);
    f.box = cpu::Box::orthorhombic(20, 9, 18);
    GbObc2 gb({1.5}, {0.9}, GbObc2::Mode::CutoffPeriodic, 5);
    gb.build({ctx, f});
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}
