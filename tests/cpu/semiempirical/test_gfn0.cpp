/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN0` (cpu/semiempirical/gfn0.h):
///        the unsupported-element refusal, the water energy and the analytic
///        forces of `launch()`. Table pins: basis_data/test_gfn0_tables.cpp.

#include <algorithm>
#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRejectsUnsupportedElement) {
    GFN0 gfn0;
    qm::expect_launch_rejects_fluorine(gfn0, {"unsupported"});
}

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy) {
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
    // xTB 6.8.0, h2o_gfn0_offeq_grad, xtbout.json partial charges.
    EXPECT_NEAR(f.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, LaunchForceMatchesCentralFiniteDifference) {
    qm::expect_force_matches_central_fd<GFN0>(qm::make_water, 1e-4, 3e-5);
}

TEST(GFN0, LaunchRetainsDispersionBeyondOrbitalOverlap) {
    auto f = qm::make_h2(25.0);
    cpu::Context ctx;
    GFN0 method;
    method.with_forces = true;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    // At 47 bohr even diffuse H overlaps vanish, inside the 60 bohr D4 cutoff.
    EXPECT_GT(f.span(kAtom_fx)[0], 0);
    EXPECT_LT(f.span(kAtom_fx)[1], 0);
}

TEST(GFN0, LaunchPreservesReflectionSymmetry) {
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 method;
    method.with_forces = true;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    for (int i = 0; i < f.nlocal(); ++i)
        EXPECT_EQ(f.span(kAtom_fz)[i], 0.0);

    f.span(kAtom_z)[1] = 1e-6;
    method.launch({ctx, f, 0, 1});
    EXPECT_NE(f.span(kAtom_fz)[1], 0.0);
}

TEST(GFN0, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<GFN0>(qm::make_water);
}

TEST(GFN0, LaunchReplacesChargesWithConstrainedEEQ) {
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0{2};
    gfn0.build({ctx, f});
    for (bool forces : {false, true}) {
        gfn0.with_forces = forces;
        auto q = f.span(kAtom_charge);
        std::fill_n(q.data(), 3, 99);
        gfn0.launch({ctx, f, 0, 0});
        EXPECT_NEAR(q[0] + q[1] + q[2], 2.0, 1e-6);
    }
}

TEST(GFN0, LaunchRejectsInvalidOccupation) {
    auto f = qm::make_water();
    cpu::Context ctx;
    for (int charge : {1, 8, -10}) {
        GFN0 gfn0{charge};
        gfn0.build({ctx, f});
        qm::expect_throw_has<std::runtime_error>(
            [&] { gfn0.launch({ctx, f, 0, 0}); },
            {charge == -10 ? "basis" : "electron count"});
    }
}

TEST(GFN0, LaunchClearsResponseAfterGeometryAndForceChanges) {
    cpu::Context ctx;
    GFN0 method;
    auto water = qm::make_water();
    method.build({ctx, water});
    method.with_forces = true;
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    method.launch({ctx, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({ctx, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    GFN0 fresh;
    fresh.with_forces = true;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
}

TEST(GFN0, BuildResizesResponseForLargerFrame) {
    cpu::Context ctx;
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    method.build({ctx, hydrogen});
    EXPECT_THROW(method.launch({ctx, water, 0, 0}), std::logic_error);
    method.build({ctx, water});
    method.with_forces = true;
    method.launch({ctx, water, 0, 0});
    EXPECT_NEAR(water.span(kAtom_charge)[0], -0.70179664, 1e-7);
}
