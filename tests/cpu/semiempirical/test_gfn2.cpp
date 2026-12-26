/// @file tests/cpu/semiempirical/test_gfn2.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN2` (cpu/semiempirical/gfn2.h):
///        the unsupported-element refusal, SCC convergence on water and the
///        analytic forces of `launch()`. Oracle energy: reg_gfn2-xtb-water;
///        table pins: basis_data/test_gfn2_xtb_tables.cpp.

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, LaunchRejectsUnsupportedElement) {
    GFN2 gfn2;
    gfn2.with_forces = false;
    qm::expect_launch_rejects_fluorine(gfn2,
                                       {"unsupported element", "H/C/N/O"});
}

TEST(GFN2, LaunchConvergesSccOnWater) {
    GFN2 gfn2;
    qm::expect_scc_converges_on_water(gfn2);
    EXPECT_EQ(gfn2.last_mulliken_dq().size(), 3u);
}

TEST(GFN2, LaunchForceMatchesCentralFiniteDifference) {
    // The SCC energy is stationary in P (Fock = ∂E/∂P, AES and D4 in the
    // Fock), so the analytic gradient is the exact derivative of E.
    qm::expect_force_matches_central_fd<GFN2>(qm::make_stretched_water, 1e-3,
                                              1.0e-4);
}

TEST(GFN2, LaunchForceSumsToZero) {
    qm::expect_net_force_zero<GFN2>(qm::make_stretched_water);
}

TEST(GFN2, LaunchRotatesForcesUnderRigidMotion) {
    auto a = qm::make_stretched_water();
    auto b = qm::make_stretched_water();
    // Rotation about x (3-4-5 triangle) moves the molecular plane.
    for (int i = 0; i < 3; ++i) {
        b.span(kAtom_x)[i] += 1.25;
        b.span(kAtom_y)[i] = 0.6 * a.span(kAtom_y)[i] - 0.5;
        b.span(kAtom_z)[i] = 0.8 * a.span(kAtom_y)[i] + 0.75;
    }
    for (auto* frame : {&a, &b}) {
        cpu::Context ctx;
        GFN2 method;
        method.with_forces = true;
        method.build({ctx, *frame});
        method.launch({ctx, *frame, 0, 0});
    }
    EXPECT_NEAR(a.meta.get(kEnergy), b.meta.get(kEnergy), 1e-8);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(b.span(kAtom_fx)[i], a.span(kAtom_fx)[i], 1e-6);
        EXPECT_NEAR(b.span(kAtom_fy)[i], 0.6 * a.span(kAtom_fy)[i], 1e-6);
        EXPECT_NEAR(b.span(kAtom_fz)[i], 0.8 * a.span(kAtom_fy)[i], 1e-6);
    }
}
