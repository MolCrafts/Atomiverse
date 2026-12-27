/// @file tests/cpu/xc/oracle/test_xc_functional.cpp
/// @brief Point-level parity of `evaluate_xc` (cpu/xc/xc_functional.h)
///        against genuine libxc, called in-process through the test-only
///        adapter `xc_libxc_oracle.h`. Built only with ATV_BUILD_XC_ORACLE=ON
///        (see README.md); tolerances and battery in `libxc_parity_helpers.h`.
///
/// Fully-polarized points (one spin = 0) are not exempted: native code must
/// handle the (1-zeta)^{-1/3} singularity the same way libxc does.

#include <cstdio>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"
#include "libxc_parity_helpers.h"
#include "xc_libxc_oracle.h"

using ATV::cpu::xc::evaluate_xc;
using ATV::cpu::xc::XCOutput;
using ATV::cpu::xc::XCType;
using ATV::test::xc_oracle::evaluate_lsda;
using ATV::test::xc_oracle::evaluate_pbe;

namespace parity = atv_test::xc;

// ── LSDA: Slater exchange + VWN5 correlation ──

TEST(XcFunctional, EvaluateXcLsdaMatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        XCOutput native = evaluate_xc(XCType::LSDA, pt.rho_a, pt.rho_b);
        XCOutput oracle = evaluate_lsda(pt.rho_a, pt.rho_b);
        parity::compare_lsda(native, oracle, pt.label, pt.rho_a + pt.rho_b);
    }
}

TEST(XcFunctional, EvaluateXcPz81MatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        const auto native = evaluate_xc(XCType::PZ81, pt.rho_a, pt.rho_b);
        const auto oracle = evaluate_lsda(pt.rho_a, pt.rho_b, true);
        parity::compare_lsda(native, oracle, pt.label, pt.rho_a + pt.rho_b);
    }
}

// ── PBE: PBE_X + PBE_C across full sigma sweep ──

TEST(XcFunctional, EvaluateXcPbeMatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        for (double sigma_diag : parity::kSigmaValues) {
            double sigma_aa = sigma_diag;
            double sigma_bb = sigma_diag;
            double sigma_ab =
                sigma_diag; // (sigma_aa + sigma_bb)/2 = sigma_diag

            char label[256];
            std::snprintf(label, sizeof(label), "%s, sigma=%.2f", pt.label,
                          sigma_diag);

            XCOutput native = evaluate_xc(XCType::PBE, pt.rho_a, pt.rho_b,
                                          sigma_aa, sigma_ab, sigma_bb);
            XCOutput oracle =
                evaluate_pbe(pt.rho_a, pt.rho_b, sigma_aa, sigma_ab, sigma_bb);
            parity::compare_gga(native, oracle, label, pt.rho_a + pt.rho_b);
        }
    }
}

TEST(XcFunctional, EvaluateXcPw86PbeMatchesLibxcAtFiniteGradient) {
    // At zero gradient QE masks the correction, including its sigma derivative.
    for (const auto& pt : parity::kPoints) {
        for (double g : {0.01, 0.1, 1.0}) {
            const auto native =
                evaluate_xc(XCType::PW86PBE, pt.rho_a, pt.rho_b, g, g, g);
            const auto oracle = evaluate_pbe(pt.rho_a, pt.rho_b, g, g, g, true);
            parity::compare_gga(native, oracle, pt.label, pt.rho_a + pt.rho_b);
        }
    }
}
