#pragma once
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include <gtest/gtest.h>
#include <limits>

namespace atv_test {
using namespace ATV;
template <class Gb>
void checkConstructorRejectsInvalidTablesAndSettings() {
    EXPECT_THROW(Gb({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(Gb({1}, {0}), std::invalid_argument);
    EXPECT_THROW(Gb({std::numeric_limits<double>::infinity()}, {1}),
                 std::invalid_argument);
    EXPECT_THROW(Gb({1}, {1}, Gb::Mode::CutoffPeriodic), std::invalid_argument);
    EXPECT_THROW(Gb({1}, {1}, Gb::Mode::NoCutoff, 0, 0), std::invalid_argument);
}

template <class Gb>
void checkBuildRejectsNonpositiveOffsetRadius() {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(1);
    Gb gb({0.08}, {1});
    EXPECT_THROW(gb.build({ctx, f}), std::invalid_argument);
}

template <class Gb>
void checkLaunchRefreshesChargeAndAddsIsolatedSelfEnergy() {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(1);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 42;
    Gb gb({1.29}, {1}, Gb::Mode::NoCutoff, 0, 1, 2, 0);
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

template <class Gb>
void checkLaunchRejectsInvalidParticleData() {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(2);
    Gb gb({1.5}, {0.9});
    gb.build({ctx, f});
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[1] = 2;
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = f.span(kAtom_x)[0];
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}

template <class Gb>
void checkLaunchRejectsPeriodicCutoffBeyondHalfWidth() {
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::md::PairList list;
    ctx.md.pair_list = &list;
    cpu::Frame f(1);
    f.box = cpu::Box::orthorhombic(20, 9, 18);
    Gb gb({1.5}, {0.9}, Gb::Mode::CutoffPeriodic, 5);
    gb.build({ctx, f});
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}
} // namespace atv_test
