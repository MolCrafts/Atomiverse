/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief GFN0 EEQ charges, energies and analytic force response.
/// See test_gfn0_elements.cpp for species, test_gfn0_neighbors.cpp for list coverage
/// and test_gfn0_orbitals.cpp for spin and fractional occupations.

#include <algorithm>
#include <cmath>
#include <numeric>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy)
{
    auto f = qm::make_water();
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
    // xTB 6.8.0, h2o_gfn0_offeq_grad, xtbout.json partial charges.
    EXPECT_NEAR(f.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, LaunchReplacesChargesWithConstrainedEEQ)
{
    auto f = qm::make_water();
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    GFN0 gfn0{2};
    gfn0.build({ctx, f});
    for (bool forces : {false, true})
    {
        auto q = f.span(kAtom_charge);
        std::fill_n(q.data(), 3, 99);
        gfn0.launch({ctx, f, 0, 0, forces});
        EXPECT_NEAR(q[0] + q[1] + q[2], 2.0, 1e-6);
    }
}

TEST(GFN0, LaunchClearsResponseAfterGeometryAndForceChanges)
{
    GFN0 method;
    auto water = qm::make_water();
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    stretched.box = {};
    cpu::FramePairs moved(stretched, 22., cpu::NeighborListMode::Full);
    method.launch({moved.context().runtime, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({moved.context().runtime, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    reference.box = stretched.box;
    GFN0 fresh;
    fresh.calc_forces(reference);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN0, BuildResizesResponseForLargerFrame)
{
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    hydrogen.box = {};
    cpu::FramePairs initial(hydrogen, 22., cpu::NeighborListMode::Full);
    method.build({initial.context().runtime, hydrogen});
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    EXPECT_THROW(method.launch({ctx, water, 0, 0}), std::logic_error);
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    EXPECT_NEAR(water.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, CalcForcesIncludesTheShortRangeBondResponse)
{
    // xTB 6.8.0, formamide_gfn0_offeq_grad, positions [Å] below.
    // --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --grad --json at 300 K.
    // TOTAL ENERGY includes -0.024625101177 Eh of short-range correction.
    // xtbout.json partial charges [e] and signed gradient [Eh/Bohr].
    constexpr int species[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{.01, .02, -.03},  {1.23, .03, .02},   {-.65, 1.19, .04},
                                 {-.52, -.93, .05}, {-.10, 2.02, -.12}, {-1.64, 1.17, .11}};
    constexpr double q[] = {.72139041, -.47056149, -1.23218023, .03062679, .49682307, .45390145};
    constexpr double gradient[][3] = {{-2.8876981519702E-02, -1.0560476738410E-02, -1.8461066498439E-02},
                                      {2.7231898984196E-03, 4.1967239337382E-03, 8.9341325611376E-03},
                                      {-2.2995788537880E-03, 2.1118113793939E-02, 8.0284140599141E-03},
                                      {1.1757944082767E-02, -6.4409386235659E-03, 3.9827315582854E-03},
                                      {1.0072485771231E-02, 3.6461938630276E-03, -4.3197905995576E-03},
                                      {6.6229406210723E-03, -1.1959616228729E-02, 1.8355789186598E-03}};
    cpu::Frame f(6);
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = species[i];
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            f.span(key)[i] = xyz[i][axis++];
    }
    GFN0 method(0, 1, 300.);
    method.calc_forces(f);
    EXPECT_NEAR(method.last_energy(), -9.981047570876 * units::kHartreeInEv, 1.e-4);
    const auto charges = method.last_charges();
    ASSERT_EQ(charges.size(), 6u);
    EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), 0., 1.e-10);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(charges[i], q[i], 1.e-7);
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = f.span(key);
        EXPECT_NEAR(std::accumulate(force.data(), force.data() + 6, 0.), 0., 1.e-9);
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(force[i], -gradient[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1.e-3);
        ++axis;
    }
    // Displace the carbon along C=O. A central difference cancels the first-order step error.
    const double force = f.span(kAtom_fx)[0];
    constexpr double h = 1.e-5; // Å
    f.span(kAtom_x)[0] += h;
    const double plus = method.calc_energy(f).energy_ha;
    f.span(kAtom_x)[0] -= 2 * h;
    const double minus = method.calc_energy(f).energy_ha;
    EXPECT_NEAR(force, (minus - plus) * units::kHartreeInEv / (2 * h), 1.e-6);
}
