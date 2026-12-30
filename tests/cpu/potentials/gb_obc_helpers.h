#pragma once
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <utility>
#include <vector>

namespace atv_test
{
using namespace ATV;
template <class Gb>
void checkConstructorRejectsInvalidTablesAndSettings()
{
    EXPECT_THROW(Gb({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(Gb({1}, {0}), std::invalid_argument);
    EXPECT_THROW(Gb({std::numeric_limits<double>::infinity()}, {1}), std::invalid_argument);
    EXPECT_THROW(Gb({1}, {1}, Gb::Mode::CutoffPeriodic), std::invalid_argument);
    EXPECT_THROW(Gb({1}, {1}, Gb::Mode::NoCutoff, 0, 0), std::invalid_argument);
}

template <class Gb>
void checkBuildRejectsNonpositiveOffsetRadius()
{
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::Frame f(1);
    Gb gb({0.08}, {1});
    EXPECT_THROW(gb.build({ctx, f}), std::invalid_argument);
}

template <class Gb>
void checkLaunchRefreshesChargeAndAddsIsolatedSelfEnergy()
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 42;
    ATV::test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    Gb gb({1.29}, {1}, Gb::Mode::NoCutoff, 0, 1, 2, 0);
    gb.build({ctx, f});
    f.meta.get(kEnergy) = 3;
    for (double q : {0., 1.})
    {
        f.span(kAtom_charge)[0] = q;
        gb.launch({ctx, f, 0, 0});
        EXPECT_EQ(gb.radius_tags()[0], 42);
        EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1.2);
        EXPECT_DOUBLE_EQ(gb.ace_energy(), 0);
        EXPECT_NEAR(f.meta.get(kEnergy), 3 - ctx.units.coulomb_constant() * q * q / 4.8, 1e-12);
    }
}

template <class Gb>
void checkLaunchScreensIsolatedIonAtEqualDielectrics()
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_charge)[0] = 1;
    ATV::test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    // No descreening, B = 1.2 Å. For both permittivities equal to 2 the
    // self energy is K (exp(-kappa B) - 1) / (4 B), even near zero salt.
    for (double kappa : {1e-18, 0.125, std::numeric_limits<double>::max()})
    {
        Gb gb({1.29}, {1}, Gb::Mode::NoCutoff, 0, 2, 2, 0, kappa);
        gb.build({ctx, f});
        gb.launch({ctx, f, 0, 0});
        const double expected = ctx.units.coulomb_constant() * std::expm1(-1.2 * kappa) / 4.8;
        EXPECT_NEAR(gb.polar_energy(), expected, 1e-12 * std::abs(expected));
        EXPECT_DOUBLE_EQ(gb.born_radii()[0], 1.2);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    }
}

template <class Gb>
void checkLaunchRejectsInvalidParticleData()
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[1] = 1;
    f.span(kAtom_x)[1] = 2;
    ATV::test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("real");
    Gb gb({1.5}, {0.9});
    gb.build({ctx, f});
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = f.span(kAtom_x)[0];
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}

template <class Gb>
void checkLaunchRejectsPeriodicCutoffBeyondHalfWidth()
{
    cpu::Context ctx;
    ctx.units = units::from_style("real");
    cpu::PairList list;
    ctx.md.pair_list = &list;
    cpu::Frame f(1);
    f.box = cpu::Box::orthorhombic(20, 9, 18);
    Gb gb({1.5}, {0.9}, Gb::Mode::CutoffPeriodic, 5);
    gb.build({ctx, f});
    EXPECT_THROW(gb.launch({ctx, f, 0, 0}), std::invalid_argument);
}

/// A solute longer than a small cell, wrapped into it, against the same solute
/// in a cell that holds it whole.
template <class Gb>
void checkLaunchKeepsTheSoluteWholeInASmallCell()
{
    constexpr int n = 24;
    constexpr double cutoff = 7;
    double energy[2]{};
    std::vector<Vec3> force[2];
    for (int k : {0, 1})
    {
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(k ? 11. : 200.);
        for (int i = 0; i < n; ++i)
        {
            f.span(kAtom_x)[i] = 1.4 * i + 0.3;
            f.span(kAtom_y)[i] = 5 + 1.1 * std::sin(1.7 * i);
            f.span(kAtom_z)[i] = 5 + 1.1 * std::cos(1.7 * i);
            f.span(kAtom_charge)[i] = 0.4 * std::cos(2.3 * i);
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_tag)[i] = i + 1;
        }
        ATV::test::ListedFrame fixture(f, cutoff);
        fixture.context.units = units::from_style("real");
        ASSERT_EQ(f.span(kAtom_image)(n - 1, 0), k ? 2 : 0);
        Gb gb({1.5}, {0.85}, Gb::Mode::CutoffNonPeriodic, cutoff);
        gb.build({fixture.context, f});
        gb.launch({fixture.context, f, 0, 0});
        energy[k] = f.meta.get(kEnergy);
        for (int i = 0; i < n; ++i)
            force[k].emplace_back(f.span(kAtom_fx)[i], f.span(kAtom_fy)[i], f.span(kAtom_fz)[i]);
    }
    EXPECT_NEAR(energy[1], energy[0], 1e-10);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR((force[1][i] - force[0][i]).norm(), 0, 1e-10) << i;
    EXPECT_GT(force[0][0].norm(), 1e-3);
}

} // namespace atv_test
