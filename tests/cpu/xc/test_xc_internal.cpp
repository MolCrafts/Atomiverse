/// @file tests/cpu/xc/test_xc_internal.cpp
/// @brief Unit tests of the per-channel XC kernels in cpu/xc/xc_internal.h:
///        the Iikura short-range B88 exchange `b88_short_range_exchange_spin`
///        (CAM-B3LYP's ITYH term) against PySCF/libxc pins
///        (`oracle/cam_b3lyp_pins.h`), exact values and analytic limits.
///
/// The live libxc comparison of `vwn_rpa_correlation`, `b88_exchange_spin`
/// and `lyp_correlation` is the opt-in `oracle/test_xc_internal.cpp`.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "oracle/cam_b3lyp_pins.h"

using namespace ATV::cpu::xc;

TEST(XcInternal, B88ShortRangeExchangeSpinMatchesLibxcItyhPins) {
    // Genuine spin-unpolarized ITYH calls recover the one-spin kernel
    // without the oracle's extreme-polarization 1-zeta cancellation.
    //
    // Band: libxc evaluates the attenuation's closed form in double just
    // below its a = 1.35 series switch, where the terms cancel. Against a
    // 60-digit evaluation of the same expression the pin at rho = 3.2e-5
    // (a = 1.333) is off by 7.1e-12 relative in vsigma, so an independently
    // correct kernel can differ from the pin by more than 1e-11 there.
    // Accuracy itself is pinned against exact values in the next test.
    constexpr double kLibxcBand = 2e-11;
    for (std::size_t i = 0; i < cam_b3lyp_pin::short_range_points.size(); ++i) {
        const auto& p = cam_b3lyp_pin::short_range_points[i];
        double energy, vrho, vsigma;
        b88_short_range_exchange_spin(p.input[0], p.input[1], 0.33, energy,
                                      vrho, vsigma);
        const std::array<double, 3> got = {energy, vrho, vsigma};
        for (std::size_t k = 0; k < got.size(); ++k)
            EXPECT_NEAR(got[k], p.output[k],
                        kLibxcBand * std::max(1.0, std::abs(p.output[k])))
                << "point=" << i << " channel=" << k;
    }
}

TEST(XcInternal, B88ShortRangeExchangeSpinIsAccurateAcrossSeriesSwitch) {
    // vsigma of ITYH-B88 (mu = 0.33, sigma = 0) on both sides of the
    // a = 1.35 switch between the closed form and the large-a series.
    // Reference: the libxc maple attenuation expression evaluated with
    // mpmath at 60 significant digits (A(a) and A'(a) exactly, then
    // vsigma = -beta rho^{-4/3} (A + a A'/2)). Holds without extended
    // long double (Apple arm64 has none).
    struct Exact {
        double rho, vsigma;
    };
    constexpr std::array<Exact, 2> exact = {{
        {3.0000000000000001e-05, -1.3113306765390006835}, // a = 1.3624 (series)
        {3.1999999999999999e-05, -1.3091450472014801258}, // a = 1.3334 (closed)
    }};
    for (const auto& e : exact) {
        double energy, vrho, vsigma;
        b88_short_range_exchange_spin(e.rho, 0.0, 0.33, energy, vrho, vsigma);
        EXPECT_NEAR(vsigma, e.vsigma, 5e-12 * std::abs(e.vsigma))
            << "rho=" << e.rho;
    }
}

TEST(XcInternal, B88ShortRangeExchangeSpinReducesToB88AtZeroMu) {
    double full, vfull, sfull, sr, vsr, ssr;
    b88_exchange_spin(0.4, 0.3, full, vfull, sfull);
    b88_short_range_exchange_spin(0.4, 0.3, 0.0, sr, vsr, ssr);
    EXPECT_DOUBLE_EQ(sr, full);
    EXPECT_DOUBLE_EQ(vsr, vfull);
    EXPECT_DOUBLE_EQ(ssr, sfull);
}

TEST(XcInternal, B88ShortRangeExchangeSpinVanishesForEmptySpin) {
    double sr, vsr, ssr;
    b88_short_range_exchange_spin(0.0, 0.0, 0.33, sr, vsr, ssr);
    EXPECT_DOUBLE_EQ(sr, 0.0);
    EXPECT_DOUBLE_EQ(vsr, 0.0);
    EXPECT_DOUBLE_EQ(ssr, 0.0);
}

TEST(XcInternal, B88ShortRangeExchangeSpinFollowsLargeMuLimit) {
    double energy, vrho, vsigma;
    constexpr double rho = 0.4, mu = 1e6;
    b88_short_range_exchange_spin(rho, 0.3, mu, energy, vrho, vsigma);
    // A(a) ~ 1/(36 a^2), so f_SR ~ -pi*rho^2/(2 mu^2),
    // independent of the B88 enhancement to leading order; the small
    // sigma derivative is retained.
    EXPECT_NEAR(energy * mu * mu, -ATV::units::pi * rho * rho / 2.0, 1e-10);
    EXPECT_NEAR(vrho * mu * mu, -ATV::units::pi * rho, 1e-10);
    EXPECT_LT(std::abs(vsigma), 1e-20);
}
