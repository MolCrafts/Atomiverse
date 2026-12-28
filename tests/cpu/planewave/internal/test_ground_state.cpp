/// @file tests/cpu/planewave/internal/test_ground_state.cpp
/// @brief Unit tests of cpu/planewave/internal/ground_state.h.

#include "atomiverse/cpu/planewave/internal/ground_state.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"

#include <gtest/gtest.h>

#include <memory>
#include <numbers>
#include <stdexcept>

using namespace ATV::cpu::pw;

namespace {

PW hydrogen(int max_iter) {
    PW method(
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        6, 1);
    method.max_iter = max_iter;
    return method;
}

/// H2 in a cube of edge 4 Å.
ATV::cpu::Frame molecule() {
    ATV::cpu::Frame frame(2);
    frame.box = ATV::cpu::Box::cubic(4.0);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 0.74 * i;
    }
    return frame;
}

} // namespace

TEST(GroundState, CopyPwParamsPreservesCorrelationCoefficients) {
    for (bool rounded_pw92 : {false, true}) {
        const PW method({std::make_shared<GthPseudopotential>(molrs::Element::H,
                                                              "GTH-PBE-q1")},
                        6, 1, ATV::cpu::xc::XCType::PBE, {}, rounded_pw92);
        EXPECT_EQ(internal::copy_pw_params(method).rounded_pw92, rounded_pw92);
    }
}

// The last mix changes the density after the last Hamiltonian was built.
TEST(GroundState, SolveGroundStateFreezesPotentialOfFinalDensity) {
    for (const bool spin : {false, true}) {
        PW method = hydrogen(1);
        method.spin_polarized = spin;
        method.multiplicity = spin ? 3 : 1;
        const auto ground = internal::solve_ground_state(molecule(), method);
        const auto& ws = *ground.workspace;
        const auto& modes = ground.setup->gv0;
        EXPECT_FALSE(ground.scf.converged);
        EXPECT_EQ(ground.scf.iterations, 1);
        EXPECT_EQ(ws.gvec, &modes);
        EXPECT_EQ(ws.wfc.size(), 0u);
        ASSERT_EQ(ground.v_eff_r.size(), spin ? 2u : 1u);
        for (int ig = 0; ig < modes.count(); ++ig) {
            const double g2 = modes.g[ig].norm_squared();
            if (g2 < 1e-12)
                EXPECT_NEAR(ws.rho_G[ig].real() * ws.omega, 2, 1e-10);
            else
                EXPECT_NEAR(
                    std::abs(ws.V_H_G[ig]
                             - 4 * std::numbers::pi / g2 * ws.rho_G[ig]),
                    0, 1e-12);
            if (spin)
                EXPECT_NEAR(std::abs(ws.rho_G[ig] - ws.rho_spin_G[0][ig]
                                     - ws.rho_spin_G[1][ig]),
                            0, 1e-14);
        }
        if (spin)
            EXPECT_GT(
                xt::amax(xt::abs(ground.v_eff_r[0] - ground.v_eff_r[1]))(),
                1e-3);
    }
}

TEST(GroundState, SolveGroundStateRejectsTs) {
    const PW method(
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        6, 1, ATV::cpu::xc::XCType::PBE, ATV::pw::TS{});
    EXPECT_THROW(internal::solve_ground_state(molecule(), method),
                 std::invalid_argument);
}
