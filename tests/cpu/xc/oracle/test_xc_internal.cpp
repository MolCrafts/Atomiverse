/// @file tests/cpu/xc/oracle/test_xc_internal.cpp
/// @brief Point-level parity of the per-channel kernels of
///        cpu/xc/xc_internal.h (`vwn_rpa_correlation`, `b88_exchange_spin`,
///        `lyp_correlation`) against genuine libxc, called in-process through
///        the test-only adapter `xc_libxc_oracle.h`. Built only with
///        ATV_BUILD_XC_ORACLE=ON (see README.md, which also records the
///        libxc 7.0.0 vs 7.1.2 LYP qualification); tolerances and battery in
///        `libxc_parity_helpers.h`.

#include <cmath>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "libxc_parity_helpers.h"
#include "xc_libxc_oracle.h"

using ATV::cpu::xc::b88_exchange_spin;
using ATV::cpu::xc::lyp_correlation;
using ATV::cpu::xc::vwn_rpa_correlation;
using ATV::cpu::xc::XCOutput;
using ATV::test::xc_oracle::evaluate_gga_c_lyp;
using ATV::test::xc_oracle::evaluate_gga_x_b88;
using ATV::test::xc_oracle::evaluate_lda_c_vwn_rpa;

namespace parity = atv_test::xc;

// ── VWN-RPA: libxc XC_LDA_C_VWN_RPA (id 8) ──
//
// vwn_rpa_correlation returns f_c [Hartree/Bohr^3] and the per-spin
// LDA potential vc_a, vc_b == df_c/drho_sigma. The oracle converts
// libxc id8 epsilon to f_c using the physical total density.

TEST(XcInternal, VwnRpaCorrelationMatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        double fc, vc_a, vc_b;
        vwn_rpa_correlation(pt.rho_a, pt.rho_b, fc, vc_a, vc_b);

        XCOutput native{};
        native.energy_density = fc;
        native.vrho_alpha = vc_a;
        native.vrho_beta = vc_b;

        XCOutput oracle = evaluate_lda_c_vwn_rpa(pt.rho_a, pt.rho_b);
        parity::compare_lsda(native, oracle, pt.label, pt.rho_a + pt.rho_b);
    }
}

// ── B88 exchange: libxc XC_GGA_X_B88 (id 106) ──
//
// b88_exchange_spin is per-spin: returns ex_s (energy per volume),
// vrho_s == d(rho_s*eps_x)/drho_s, vsigma_ss == d(rho_s*eps_x)/dsigma_ss.
// libxc's spin-polarized B88 reports exc = (ex_a + ex_b)/rho_total, the
// per-spin vrho/vsigma directly, and vsigma_ab == 0 (B88 has no
// cross-spin gradient term).

TEST(XcInternal, B88ExchangeSpinMatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        for (double sigma_diag : parity::kSigmaValues) {
            const double sigma_aa = sigma_diag;
            const double sigma_bb = sigma_diag;
            const double sigma_ab = sigma_diag;

            char label[256];
            std::snprintf(label, sizeof(label), "%s, sigma=%.2f", pt.label,
                          sigma_diag);

            double ex_a, vrho_a, vsigma_aa;
            double ex_b, vrho_b, vsigma_bb;
            b88_exchange_spin(pt.rho_a, sigma_aa, ex_a, vrho_a, vsigma_aa);
            b88_exchange_spin(pt.rho_b, sigma_bb, ex_b, vrho_b, vsigma_bb);

            XCOutput native{};
            native.energy_density = ex_a + ex_b;
            native.vrho_alpha = vrho_a;
            native.vrho_beta = vrho_b;
            native.vsigma_aa = vsigma_aa;
            native.vsigma_ab = 0.0;
            native.vsigma_bb = vsigma_bb;

            XCOutput oracle = evaluate_gga_x_b88(pt.rho_a, pt.rho_b, sigma_aa,
                                                 sigma_ab, sigma_bb);
            parity::compare_gga(native, oracle, label, pt.rho_a + pt.rho_b);
        }
    }
}

// ── LYP correlation: libxc XC_GGA_C_LYP (id 131) ──
//
// lyp_correlation returns f_c [Hartree/Bohr^3] and its five density/gradient
// derivatives. Only the external oracle converts libxc epsilon to f_c.

TEST(XcInternal, LypCorrelationMatchesLibxc) {
    for (const auto& pt : parity::kPoints) {
        for (double sigma_diag : parity::kSigmaValues) {
            const double sigma_aa = sigma_diag;
            const double sigma_bb = sigma_diag;
            const double sigma_ab = sigma_diag;

            char label[256];
            std::snprintf(label, sizeof(label), "%s, sigma=%.2f", pt.label,
                          sigma_diag);

            double fc, vc_a, vc_b, vsigma_aa, vsigma_ab, vsigma_bb;
            lyp_correlation(pt.rho_a, pt.rho_b, sigma_aa, sigma_ab, sigma_bb,
                            fc, vc_a, vc_b, vsigma_aa, vsigma_ab, vsigma_bb);

            XCOutput native{};
            native.energy_density = fc;
            native.vrho_alpha = vc_a;
            native.vrho_beta = vc_b;
            native.vsigma_aa = vsigma_aa;
            native.vsigma_ab = vsigma_ab;
            native.vsigma_bb = vsigma_bb;

            XCOutput oracle = evaluate_gga_c_lyp(pt.rho_a, pt.rho_b, sigma_aa,
                                                 sigma_ab, sigma_bb);
            parity::compare_gga(native, oracle, label, pt.rho_a + pt.rho_b);
        }
    }
}

// ── Batched closed-shell PBE: libxc XC_GGA_X_PBE + XC_GGA_C_PBE ──
//
// restricted_pbe_batches takes total density and total gradient. Each
// libxc call sees ρ_α = ρ_β = ρ/2 and σ_αα = σ_αβ = σ_ββ = |∇ρ|²/4; the
// per-channel flux is (vσ_αα + vσ_αβ/2) ∇ρ.

TEST(XcInternal, RestrictedPbeBatchesMatchesLibxc) {
    constexpr int n = 32;
    std::vector<double> rho(n), gx(n), gy(n), gz(n);
    for (int i = 0; i < n; ++i) {
        const auto& pt = parity::kPoints[i % 5];
        rho[i] = 2 * pt.rho_a;
        const double g =
            std::sqrt(4 * parity::kSigmaValues[i % 4]) / std::sqrt(3.0);
        gx[i] = g;
        gy[i] = -g;
        gz[i] = g;
    }
    std::vector<double> energy(n), potential(n), fx(n), fy(n), fz(n);
    const double* grad[3] = {gx.data(), gy.data(), gz.data()};
    double* flux[3] = {fx.data(), fy.data(), fz.data()};
    const int done = ATV::cpu::xc::restricted_pbe_batches(
        n, rho.data(), grad, energy.data(), potential.data(), flux);
    ASSERT_GT(done, 0);
    for (int i = 0; i < done; ++i) {
        const double sigma = gx[i] * gx[i] + gy[i] * gy[i] + gz[i] * gz[i];
        const auto oracle = ATV::test::xc_oracle::evaluate_pbe(
            rho[i] / 2, rho[i] / 2, sigma / 4, sigma / 4, sigma / 4);
        XCOutput native{};
        native.energy_density = energy[i];
        native.vrho_alpha = native.vrho_beta = potential[i];
        parity::compare_lsda(native, oracle, "restricted PBE batch", rho[i]);
        const double factor = oracle.vsigma_aa + oracle.vsigma_ab / 2;
        parity::expect_channel(fx[i], factor * gx[i], "flux x",
                               "restricted PBE batch");
    }
}
