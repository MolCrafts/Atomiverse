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

TEST(GFN2, BuildRejectsUnsupportedElement) {
    GFN2 method;
    cpu::Context ctx;
    auto f = qm::make_fluorine_atom();
    try {
        method.build({ctx, f});
        FAIL() << "expected throw for unsupported Z";
    } catch (const std::runtime_error& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("unsupported element"), std::string::npos);
        EXPECT_NE(msg.find("H/C/N/O"), std::string::npos);
    }
}

TEST(GFN2, LaunchReusesWorkspaceUntilBasisSizeChanges) {
    GFN2 method;
    method.with_forces = true;
    cpu::Context ctx;
    auto water = qm::make_water();
    auto stretched = qm::make_stretched_water();
    auto h2 = qm::make_h2();
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    const double initial = method.last_energy();
    method.launch({ctx, stretched, 0, 1});
    EXPECT_NE(method.last_energy(), initial);
    method.launch({ctx, water, 0, 2});
    EXPECT_NEAR(method.last_energy(), initial, 1e-10);
    EXPECT_THROW(method.launch({ctx, h2, 0, 3}), std::logic_error);
    method.build({ctx, h2});
    method.launch({ctx, h2, 0, 4});
    EXPECT_LT(method.last_scc_residual(), method.scc_tol);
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

TEST(GFN2, LaunchPreservesElectronCountAtLooseSccTolerance) {
    // A first-order orbital rotation alone is not S-orthonormal. Even
    // loose convergence must publish charges from a diagonalized density.
    auto water = qm::make_stretched_water();
    cpu::Context ctx;
    GFN2 method;
    method.scc_tol = 1e-3;
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    const auto& q = method.last_mulliken_dq();
    ASSERT_EQ(q.size(), 3u);
    EXPECT_NEAR(q[0] + q[1] + q[2], 0., 1e-12);
}

TEST(GFN2, LaunchHandlesEmptyAndFullOccupiedSpaces) {
    for (int charge : {2, -2}) {
        auto h2 = qm::make_h2();
        cpu::Context ctx;
        GFN2 method(charge);
        method.build({ctx, h2});
        method.launch({ctx, h2, 0, 0});
        const auto& q = method.last_mulliken_dq();
        ASSERT_EQ(q.size(), 2u);
        EXPECT_NEAR(q[0] + q[1], charge, 1e-12);
    }
}
