#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/scf/d3_zero.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::scf::D3Zero;

TEST(D3Zero, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(D3Zero(-1), std::invalid_argument);
    EXPECT_THROW(D3Zero(1, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(D3Zero(1, 1, 0), std::invalid_argument);
    EXPECT_THROW(D3Zero(1, 1, 1, std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(D3Zero(1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(D3Zero(1, 1, 1, 1, 40, -1), std::invalid_argument);
}

TEST(D3Zero, LaunchAccumulatesInRunUnitsAndHonorsForceRequests)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 2;
    for (auto k : {kAtom_x, kAtom_y, kAtom_z})
        f.span(k)[0] = f.span(k)[1] = 0;
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        f.span(k)[0] = f.span(k)[1] = 0;
    cpu::Context ctx;
    ctx.units = units::from_style("electron");
    D3Zero d3{1, 0, 1, 1, 4, 8};
    d3.build({ctx, f});
    f.span(kAtom_x)[1] = 6;
    f.meta.set(kEnergy, 0.);
    d3.launch({ctx, f, 0, 0, true, false});
    const double energy = f.meta.get(kEnergy);
    const double force = f.span(kAtom_fx)[0];
    EXPECT_LT(energy, 0);
    EXPECT_GT(force, 0);
    EXPECT_DOUBLE_EQ(force, -f.span(kAtom_fx)[1]);
    // H-He is entry 1 of the triangular vdW table, in Angstrom.
    const double x = 1.8547 / (6 * units::kBohrInAngstrom);
    const double damp = 1 / (1 + 6 * std::pow(x, 14));
    EXPECT_NEAR(force, energy * (14 * (1 - damp) - 6) / 6, 1e-18);
    d3.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2 * energy);
    ctx.exec.forces_requested = false;
    d3.launch({ctx, f, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], force);
    ctx.exec.forces_requested = true;
    f.span(kAtom_x)[1] = 9;
    f.meta.set(kEnergy, 0.);
    d3.launch({ctx, f, 0, 0, true, false});
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], force);
    ctx.units = units::from_style("metal");
    d3.build({ctx, f});
    f.span(kAtom_x)[1] = 6 * units::kBohrInAngstrom;
    d3.launch({ctx, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), energy * units::kHartreeInEv, 1e-16);
    EXPECT_NEAR(f.span(kAtom_fx)[0], force * (1 + units::kHartreePerBohrInEvPerAngstrom), 1e-16);
}

TEST(D3Zero, LaunchIncludesCoordinationDerivativeAfterDisplacement)
{
    cpu::Frame f(3);
    cpu::Context ctx;
    ctx.units = units::from_style("electron");
    D3Zero d3;
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = i == 0 ? 6 : 8;
        f.span(kAtom_x)[i] = i == 2 ? -4 : 0;
        f.span(kAtom_y)[i] = i == 2 ? 3 : 0;
        f.span(kAtom_z)[i] = 0;
    }
    d3.build({ctx, f});
    auto energy = [&](double x, bool forces) {
        f.span(kAtom_x)[1] = x;
        f.meta.set(kEnergy, 0.);
        d3.launch({ctx, f, 0, 0, forces, false});
        return f.meta.get(kEnergy);
    };
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(k).data(), 3, 0.);
    constexpr double r = 3.5;
    constexpr double h = 1e-5;
    energy(r, true);
    const double left = energy(r - h, false);
    const double right = energy(r + h, false);
    EXPECT_NEAR(f.span(kAtom_fx)[1], (left - right) / (2 * h), 1e-12);
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        EXPECT_NEAR(f.span(k)[0] + f.span(k)[1] + f.span(k)[2], 0, 1e-18);
}
} // namespace

TEST(D3Zero, LaunchAccumulatesAtmWithAndWithoutForces)
{
    // simple-dftd3 1.7.0, dftd3_get_dispersion, isolated PBE-D3(0),
    // s9=1, alpha=14, cutoffs 60/40/40 Bohr. E and -gradient in atomic units.
    constexpr int elements[] = {8, 6, 7};
    constexpr double xyz[][3] = {{-4.1, .6, 0}, {0, 0, .1}, {4.3, .9, -.3}};
    cpu::Frame f(3);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = elements[i];
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    cpu::Context ctx;
    ctx.units = units::from_style("electron");
    cpu::CellList cells(60, .3);
    cpu::PairList list;
    cells.init(f, 60.3);
    cells.build(f);
    cells.refresh_half(f, 3, list);
    list.cutoff = 60;
    ctx.md.pair_list = &list;
    ctx.md.neighbor_skin = cells.skin();
    D3Zero d3{1, .722, 1.217, 1, 40, 60, 1};
    d3.build({ctx, f});
    for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(k).data(), 3, 0.);
    f.meta.set(kEnergy, 1.);
    d3.launch({ctx, f, 0, 0, false, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 1 - .00021541503356091186, 1e-10);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    d3.launch({ctx, f, 0, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergy), 1 - 2 * .00021541503356091186, 1e-10);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -9.456279059601814e-5, 1e-9);
}
