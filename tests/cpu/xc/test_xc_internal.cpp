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
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "oracle/cam_b3lyp_pins.h"
#include "oracle/cam_extremes.h"
#include "oracle/libxc_parity_helpers.h"

using namespace ATV::cpu::xc;

TEST(XcInternal, B88ShortRangeExchangeSpinMatchesLibxcItyhPins)
{
    // Genuine spin-unpolarized ITYH calls recover the one-spin kernel
    // without the oracle's extreme-polarization 1-zeta cancellation.
    for (const auto& spin : cam_extremes::spins)
    {
        SCOPED_TRACE(::testing::PrintToString(spin.input));
        double energy = 0;
        double vrho = 0;
        double vsigma = 0;
        b88_short_range_exchange_spin(spin.input[0], spin.input[1], 0.33, energy, vrho, vsigma);
        atv_test::xc::compare_ityh({energy, vrho, vsigma}, spin.output, "LibXC", spin.input[0]);
    }

    // Historical band: libxc evaluates the attenuation's closed form in double just
    // below its a = 1.35 series switch, where the terms cancel. Against a
    // 60-digit evaluation of the same expression the pin at rho = 3.2e-5
    // (a = 1.333) is off by 7.1e-12 relative in vsigma, so an independently
    // correct kernel can differ from the pin by more than 1e-11 there.
    // Accuracy itself is pinned against exact values in the next test.
    constexpr double kLibxcBand = 2e-11;
    for (std::size_t i = 0; i < cam_b3lyp_pin::short_range_points.size(); ++i)
    {
        const auto& p = cam_b3lyp_pin::short_range_points[i];
        double energy = 0;
        double vrho = 0;
        double vsigma = 0;
        b88_short_range_exchange_spin(p.input[0], p.input[1], 0.33, energy, vrho, vsigma);
        const std::array<double, 3> got = {energy, vrho, vsigma};
        for (std::size_t k = 0; k < got.size(); ++k)
        {
            EXPECT_NEAR(got[k], p.output[k], kLibxcBand * std::max(1.0, std::abs(p.output[k])))
                << "point=" << i << " channel=" << k;
        }
    }
}

TEST(XcInternal, B88ShortRangeExchangeSpinIsAccurateAcrossSeriesSwitch)
{
    // vsigma of ITYH-B88 (mu = 0.33, sigma = 0) on both sides of the
    // current and historical switches between closed form and series.
    // Reference: the libxc maple attenuation expression evaluated with
    // mpmath at 60 significant digits (A(a) and A'(a) exactly, then
    // vsigma = -beta rho^{-4/3} (A + a A'/2)). Holds without extended
    // long double (Apple arm64 has none).
    struct Exact
    {
        double rho, vsigma;
    };
    constexpr std::array<Exact, 4> exact = {{
        {7.5e-5, -1.2703222488519170428},                 // a = 1.0038
        {7.6e-5, -1.2695440388483076174},                 // a = 0.9994
        {3.0000000000000001e-05, -1.3113306765390006835}, // a = 1.3624 (series)
        {3.1999999999999999e-05, -1.3091450472014801258}, // a = 1.3334 (formerly closed)
    }};
    for (const auto& e : exact)
    {
        double energy = 0;
        double vrho = 0;
        double vsigma = 0;
        b88_short_range_exchange_spin(e.rho, 0.0, 0.33, energy, vrho, vsigma);
        EXPECT_NEAR(vsigma, e.vsigma, 5e-12 * std::abs(e.vsigma)) << "rho=" << e.rho;
    }
}

TEST(XcInternal, B88ShortRangeExchangeSpinReducesToB88AtZeroMu)
{
    double full = 0;
    double vfull = 0;
    double sfull = 0;
    double sr = 0;
    double vsr = 0;
    double ssr = 0;
    b88_exchange_spin(0.4, 0.3, full, vfull, sfull);
    b88_short_range_exchange_spin(0.4, 0.3, 0.0, sr, vsr, ssr);
    EXPECT_DOUBLE_EQ(sr, full);
    EXPECT_DOUBLE_EQ(vsr, vfull);
    EXPECT_DOUBLE_EQ(ssr, sfull);
}

TEST(XcInternal, B88ShortRangeExchangeSpinVanishesForEmptySpin)
{
    double sr = 0;
    double vsr = 0;
    double ssr = 0;
    b88_short_range_exchange_spin(0.0, 0.0, 0.33, sr, vsr, ssr);
    EXPECT_DOUBLE_EQ(sr, 0.0);
    EXPECT_DOUBLE_EQ(vsr, 0.0);
    EXPECT_DOUBLE_EQ(ssr, 0.0);
}

TEST(XcInternal, B88ShortRangeExchangeSpinFollowsLargeMuLimit)
{
    double energy = 0;
    double vrho = 0;
    double vsigma = 0;
    constexpr double rho = 0.4;
    constexpr double mu = 1e6;
    b88_short_range_exchange_spin(rho, 0.3, mu, energy, vrho, vsigma);
    // A(a) ~ 1/(36 a^2), so f_SR ~ -pi*rho^2/(2 mu^2),
    // independent of the B88 enhancement to leading order; the small
    // sigma derivative is retained.
    EXPECT_NEAR(energy * mu * mu, -ATV::units::pi * rho * rho / 2.0, 1e-10);
    EXPECT_NEAR(vrho * mu * mu, -ATV::units::pi * rho, 1e-10);
    EXPECT_LT(std::abs(vsigma), 1e-20);
}

namespace
{
// Closed-shell sample battery for the batched PBE kernel: points below the
// 1e-12 density cutoff, zero gradient, large reduced gradient s and ordinary
// valence densities. 37 points always leave a scalar tail (no xsimd double
// batch is wider than eight lanes).
struct ClosedShellPoints
{
    std::vector<double> rho, gx, gy, gz;
};
ClosedShellPoints closed_shell_points()
{
    ClosedShellPoints p;
    for (int i = 0; i < 37; ++i)
    {
        double rho = 1e-3 * (1 + i) + 0.07 * (i % 5);
        double scale = 0.05 * (i % 7);
        if (i % 9 == 0)
            rho = 5e-13; // below the cutoff
        if (i % 9 == 4)
            scale = 0; // zero gradient
        if (i % 9 == 7)
        {
            rho = 2e-6; // s = |grad rho| / (2 kF rho) >> 1
            scale = 3e-3;
        }
        p.rho.push_back(rho);
        p.gx.push_back(scale * std::sin(0.7 * i));
        p.gy.push_back(scale * std::cos(1.1 * i));
        p.gz.push_back(scale * (0.3 - 0.01 * i));
    }
    return p;
}
void expect_close(double actual, double expected, const char* what, int i)
{
    const double bound = std::max(1e-12, 1e-12 * std::max(std::abs(actual), std::abs(expected)));
    EXPECT_LE(std::abs(actual - expected), bound) << what << " at point " << i << ": " << actual << " vs " << expected;
}
} // namespace

TEST(XcInternal, RestrictedPbeBatchesMatchesScalarClosedShellPbe)
{
    for (bool rounded_pw92 : {false, true})
    {
        const auto p = closed_shell_points();
        const int n = static_cast<int>(p.rho.size());
        std::vector<double> energy(n, -1);
        std::vector<double> potential(n, -1);
        std::vector<double> fx(n);
        std::vector<double> fy(n);
        std::vector<double> fz(n);
        const double* grad[3] = {p.gx.data(), p.gy.data(), p.gz.data()};
        double* flux[3] = {fx.data(), fy.data(), fz.data()};
        const int done =
            restricted_pbe_batches(n, p.rho.data(), grad, energy.data(), potential.data(), flux, rounded_pw92);
        ASSERT_GT(done, 0);
        ASSERT_LE(done, n);
        ASSERT_LT(n - done, 8) << "only the tail is left to the caller";
        for (int i = 0; i < done; ++i)
        {
            const double sigma = p.gx[i] * p.gx[i] + p.gy[i] * p.gy[i] + p.gz[i] * p.gz[i];
            const double half = p.rho[i] / 2;
            const double quarter = sigma / 4;
            const auto scalar = evaluate_xc(XCType::PBE, half, half, quarter, quarter, quarter, rounded_pw92);
            expect_close(energy[i], scalar.energy_density, "energy", i);
            expect_close(potential[i], scalar.vrho_alpha, "potential", i);
            // Per-channel flux 2 vσ_αα ∇ρ_α + vσ_αβ ∇ρ_β with ∇ρ_σ = ∇ρ/2.
            const double factor = scalar.vsigma_aa + scalar.vsigma_ab / 2;
            expect_close(fx[i], factor * p.gx[i], "flux x", i);
            expect_close(fy[i], factor * p.gy[i], "flux y", i);
            expect_close(fz[i], factor * p.gz[i], "flux z", i);
            if (p.rho[i] < 1e-12)
            {
                EXPECT_EQ(energy[i], 0);
                EXPECT_EQ(potential[i], 0);
                EXPECT_EQ(fx[i], 0);
            }
        }
        // The tail is untouched.
        for (int i = done; i < n; ++i)
            EXPECT_EQ(energy[i], -1);
    }
}

TEST(XcInternal, B88ExchangeSpinMatchesPolarizedPins)
{
    for (const auto& p : cam_extremes::points)
    {
        const auto& [a, b, aa, ab, bb] = p.input;
        SCOPED_TRACE(::testing::PrintToString(p.input));
        XCOutput v{};
        double ea = 0;
        double eb = 0;
        b88_exchange_spin(a, aa, ea, v.vrho_alpha, v.vsigma_aa);
        b88_exchange_spin(b, bb, eb, v.vrho_beta, v.vsigma_bb);
        v.energy_density = b88_energy_density(a, b, ea + eb);
        atv_test::xc::compare_pin(v, p.b88, "b88", a + b);
    }
}

TEST(XcInternal, B88ShortRangeExchangeSpinMatchesPolarizedPins)
{
    for (const auto& p : cam_extremes::points)
    {
        const auto& [a, b, aa, ab, bb] = p.input;
        SCOPED_TRACE(::testing::PrintToString(p.input));
        XCOutput v{};
        double ea = 0;
        double eb = 0;
        b88_short_range_exchange_spin(a, aa, 0.33, ea, v.vrho_alpha, v.vsigma_aa);
        b88_short_range_exchange_spin(b, bb, 0.33, eb, v.vrho_beta, v.vsigma_bb);
        v.energy_density = b88_energy_density(a, b, ea + eb);
        atv_test::xc::compare_pin(v, p.ityh, "ityh", a + b);
    }
}

TEST(XcInternal, LypCorrelationMatchesPolarizedPins)
{
    for (const auto& p : cam_extremes::points)
    {
        const auto& [a, b, aa, ab, bb] = p.input;
        SCOPED_TRACE(::testing::PrintToString(p.input));
        XCOutput v{};
        lyp_correlation(a, b, aa, ab, bb, v.energy_density, v.vrho_alpha, v.vrho_beta, v.vsigma_aa, v.vsigma_ab,
                        v.vsigma_bb);
        atv_test::xc::compare_pin(v, p.lyp, "lyp", a + b);
    }
}
