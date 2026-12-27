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

TEST(BuiltinXc, EvaluateBatchPw86PbeMatchesLibxcAcrossQeMask) {
    using namespace ATV::electronic;
    const ATV::cpu::xc::BuiltinXc functional(XCType::PW86PBE);
    for (auto spin : {XcSpin::Restricted, XcSpin::Collinear}) {
        const bool restricted = spin == XcSpin::Restricted;
        // Probe each QE cutoff independently. Scale sigma with rho^(8/3)
        // for finite reduced gradients at the density cutoff.
        const std::array a{0.3, 0.4, 5e-11, 2e-10, 0.3, 0.3};
        const std::array b{0.2, 0.1, 8e-11, 3e-10, 0.2, 0.2};
        const std::array aa{0.0, 0.11, 2e-27, 5e-26, 2e-20, 5e-21};
        const std::array ab{0.0, -0.03, 1e-27, 2e-26, 1e-20, 2e-21};
        const std::array bb{0.0, 0.08, 4e-27, 3e-26, 4e-20, 3e-21};
        XcBatch in{spin,
                   a,
                   restricted ? a : b,
                   aa,
                   restricted ? aa : ab,
                   restricted ? aa : bb};
        std::array<double, a.size()> e{}, va{}, vb{}, sa{}, sab{}, sb{},
            energy{};
        XcOutput out{e, va, vb, sa, sab, sb};
        functional.evaluate(in, XcOrder::First, out);
        XcOutput only{energy};
        functional.evaluate(in, XcOrder::Energy, only);
        for (std::size_t i = 0; i < a.size(); ++i) {
            SCOPED_TRACE(i);
            const auto oracle =
                evaluate_pbe(a[i], in.rho_beta[i], aa[i], in.sigma_ab[i],
                             in.sigma_bb[i], true);
            parity::compare_gga({e[i], va[i], vb[i], sa[i], sab[i], sb[i]},
                                oracle, restricted ? "restricted" : "collinear",
                                a[i] + in.rho_beta[i]);
            EXPECT_DOUBLE_EQ(energy[i], e[i]);
        }
    }
}

TEST(BuiltinXc, EvaluateBatchPw86PbePreservesSharedCorrelationInDiluteTails) {
    using namespace ATV::electronic;
    // At very large reduced gradients, the mixed derivative of PBE
    // correlation suffers cancellation. Exchange must contribute exactly
    // zero to it in both implementations.
    const std::array a{5e-11, 2e-10, 5e-11, 2e-10};
    const std::array b{5e-11, 2e-10, 8e-11, 3e-10};
    const std::array aa{2e-20, 5e-21, 2e-20, 5e-21};
    const std::array ab{2e-20, 5e-21, 1e-20, 2e-21};
    const std::array bb{2e-20, 5e-21, 4e-20, 3e-21};
    XcBatch in{XcSpin::Collinear, a, b, aa, ab, bb};
    std::array<double, 4> e{}, va{}, vb{}, sa{}, sab{}, sb{};
    XcOutput out{e, va, vb, sa, sab, sb};
    ATV::cpu::xc::BuiltinXc(XCType::PW86PBE).evaluate(in, XcOrder::First, out);
    for (std::size_t i = 0; i < a.size(); ++i) {
        SCOPED_TRACE(i);
        const auto ref = evaluate_pbe(a[i], b[i], aa[i], ab[i], bb[i], true);
        const auto pbe =
            evaluate_xc(XCType::PBE, a[i], b[i], aa[i], ab[i], bb[i]);
        const auto pbe_ref = evaluate_pbe(a[i], b[i], aa[i], ab[i], bb[i]);
        parity::compare_gga(pbe, pbe_ref, "PBE tail", a[i] + b[i]);
        EXPECT_NEAR(pbe.vsigma_ab, pbe_ref.vsigma_ab, parity::kAbsTol);
        EXPECT_NEAR(sab[i], ref.vsigma_ab, parity::kAbsTol);
        EXPECT_DOUBLE_EQ(sab[i], pbe.vsigma_ab);
        EXPECT_DOUBLE_EQ(ref.vsigma_ab, pbe_ref.vsigma_ab);
        parity::compare_gga({e[i], va[i], vb[i], sa[i], sab[i], sb[i]}, ref,
                            "tail", a[i] + b[i]);
    }
}
