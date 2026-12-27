/// @file tests/cpu/xc/test_xc_functional.cpp
/// @brief Unit tests of cpu/xc/xc_functional.h: the functional metadata
///        (`is_gga`, `hybrid_exchange_fraction`, `hybrid_pt2_fraction`,
///        `rsh_exchange_params`, `is_pbe_family`, `pbe_parameters`), the
///        point kernel `evaluate_xc` for LSDA, the PBE family, optB88-vdW,
///        GTH Padé and CAM-B3LYP, and the batch provider `BuiltinXc`.
///
/// LSDA goldens are an independent Slater + VWN5 implementation written from
/// the original publications (Dirac 1930; Vosko, Wilk, Nusair 1980, param. V);
/// the Padé golden is the GTH [3/4] formula (PRB 54, 1703 (1996)); CAM-B3LYP
/// is pinned against PySCF/libxc values in `oracle/cam_b3lyp_pins.h`.
/// The live libxc comparison is the opt-in `oracle/test_xc_functional.cpp`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"
#include "oracle/cam_b3lyp_pins.h"
#include "oracle/cam_extremes.h"
#include "oracle/libxc_parity_helpers.h"

using namespace ATV::cpu::xc;

namespace {

constexpr double kPi = 3.14159265358979323846;

// ── Independent Slater exchange (spin-polarized uniform electron gas) ──
// E_x = -C_x_spin ∫ [ρ_α^{4/3} + ρ_β^{4/3}] dτ, C_x_spin = 2^{1/3} (3/4)(3/π)^{1/3}
struct SlaterRef {
    double energy_density; // energy per volume
    double vrho_a;         // ∂(ε_x ρ)/∂ρ_α = -(4/3) C_x_spin ρ_α^{1/3}
    double vrho_b;

    static SlaterRef compute(double rho_a, double rho_b) {
        double Cx = (3.0 / 4.0) * std::cbrt(3.0 / kPi);
        double Cx_spin = std::cbrt(2.0) * Cx;
        double ra43 = std::pow(rho_a, 4.0 / 3.0);
        double rb43 = std::pow(rho_b, 4.0 / 3.0);
        double fx = -Cx_spin * (ra43 + rb43);

        SlaterRef ref;
        ref.energy_density = fx;
        ref.vrho_a = -(4.0 / 3.0) * Cx_spin * std::cbrt(rho_a);
        ref.vrho_b = -(4.0 / 3.0) * Cx_spin * std::cbrt(rho_b);
        return ref;
    }
};

// ── Independent VWN5 correlation ──
struct VwnRefParams {
    double A, x0, b, c;
};

// VWN5 params: A converted from Rydberg to Hartree (÷2)
constexpr VwnRefParams kP = {0.0310907, -0.10498, 3.72744, 12.9352};
constexpr VwnRefParams kF = {0.01554535, -0.32500, 7.06042, 18.0578};
constexpr VwnRefParams kA = {-1.0 / (6.0 * kPi * kPi), -0.0047584, 1.13107,
                             13.0045};

// VWN5 Padé approximant F(x), Eq. 4.4 in Vosko et al. 1980
double vwn5_F(double x, const VwnRefParams& p) {
    double X = x * x + p.b * x + p.c;
    double X0 = p.x0 * p.x0 + p.b * p.x0 + p.c;
    double Q = std::sqrt(4.0 * p.c - p.b * p.b);
    double atanQ = std::atan2(Q, 2.0 * x + p.b);

    double t1 = std::log(x * x / X);
    double t2 = 2.0 * p.b / Q * atanQ;
    double t3 = -p.b * p.x0 / X0
                * (std::log((x - p.x0) * (x - p.x0) / X)
                   + 2.0 * (p.b + 2.0 * p.x0) / Q * atanQ);
    return p.A * (t1 + t2 + t3);
}

// Spin interpolation f(ζ) = [(1+ζ)^{4/3} + (1-ζ)^{4/3} - 2] / [2(2^{1/3}-1)]
double spin_f(double zeta) {
    double denom = 2.0 * (std::cbrt(2.0) - 1.0);
    return (std::pow(1.0 + zeta, 4.0 / 3.0) + std::pow(1.0 - zeta, 4.0 / 3.0)
            - 2.0)
           / denom;
}

// ε_c(r_s, ζ) for VWN5 (unpolarized: ζ=0 → ε_c = ε_c^P)
double vwn5_ec(double rho_a, double rho_b) {
    double rho = rho_a + rho_b;
    double rs = std::cbrt(3.0 / (4.0 * kPi * rho));
    double x = std::sqrt(rs);
    double zeta = (rho_a - rho_b) / rho;
    zeta = std::max(-1.0 + 1e-14, std::min(1.0 - 1e-14, zeta));

    double ecP = vwn5_F(x, kP);
    double ecF = vwn5_F(x, kF);
    double ac = vwn5_F(x, kA);
    double fz = spin_f(zeta);
    double z4 = zeta * zeta * zeta * zeta;

    double fppZero = 4.0 / (9.0 * (std::cbrt(2.0) - 1.0));
    return ecP + ac * fz / fppZero * (1.0 - z4) + (ecF - ecP) * fz * z4;
}

// PADE f_xc [Hartree/Bohr^3] at (ra, rb).
double pade_energy_density(double ra, double rb) {
    return evaluate_xc(XCType::PADE, ra, rb).energy_density;
}

struct PadePt {
    double ra, rb;
    const char* label;
};

constexpr PadePt kPadePoints[] = {
    {0.5, 0.5, "unpolarized rho=1"}, {0.8, 0.2, "polarized 0.8/0.2"},
    {1.0, 0.05, "highly polarized"}, {1.0e-3, 5.0e-4, "low density"},
    {50.0, 30.0, "high density"},
};

} // namespace

// ═════════════════════════════════════════════════════════════════════════
// Functional metadata
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, IsGgaHoldsForGradientDependentFunctionals) {
    for (const auto type :
         {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE,
          XCType::OptB88VdW, XCType::CAMB3LYP}) {
        EXPECT_TRUE(is_gga(type)) << static_cast<int>(type);
    }
}

TEST(XcFunctional, HybridExchangeFractionReturnsExactExchangeAdmixture) {
    for (const auto type : {XCType::PBEsol, XCType::RevPBE, XCType::RPBE,
                            XCType::PW86PBE, XCType::OptB88VdW, XCType::PW92}) {
        EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(type), 0.0)
            << static_cast<int>(type);
    }
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::B3LYP), 0.20);
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::PBE0), 0.25);
    EXPECT_DOUBLE_EQ(hybrid_exchange_fraction(XCType::CAMB3LYP), 0.19);
}

TEST(XcFunctional, HybridPt2FractionIsZeroForNonDoubleHybrids) {
    for (const auto type :
         {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE,
          XCType::OptB88VdW, XCType::CAMB3LYP, XCType::PW92}) {
        EXPECT_DOUBLE_EQ(hybrid_pt2_fraction(type), 0.0)
            << static_cast<int>(type);
    }
}

TEST(XcFunctional, RshExchangeParamsReturnsYanaiSetForCamB3lyp) {
    const auto p = rsh_exchange_params(XCType::CAMB3LYP);
    EXPECT_DOUBLE_EQ(p.alpha, 0.19);
    EXPECT_DOUBLE_EQ(p.beta, 0.46);
    EXPECT_DOUBLE_EQ(p.mu, 0.33);
}

TEST(XcFunctional, RshExchangeParamsIsZeroForPureFunctionals) {
    for (auto t : {XCType::LSDA, XCType::PBE, XCType::BLYP}) {
        const auto p = rsh_exchange_params(t);
        EXPECT_DOUBLE_EQ(p.alpha, 0.0) << static_cast<int>(t);
        EXPECT_DOUBLE_EQ(p.beta, 0.0) << static_cast<int>(t);
        EXPECT_DOUBLE_EQ(p.mu, 0.0) << static_cast<int>(t);
    }
}

TEST(XcFunctional, RshExchangeParamsPreservesGlobalHybridExchange) {
    for (const auto& [type, alpha] :
         {std::pair{XCType::B3LYP, 0.20}, std::pair{XCType::PBE0, 0.25}}) {
        SCOPED_TRACE(static_cast<int>(type));
        const auto p = rsh_exchange_params(type);
        EXPECT_DOUBLE_EQ(p.alpha, alpha);
        EXPECT_DOUBLE_EQ(p.beta, 0.0);
        EXPECT_DOUBLE_EQ(p.mu, 0.0);
    }
}

TEST(XcFunctional, IsPbeFamilyRejectsOtherFunctionals) {
    // A hybrid's semi-local PBE contribution is not the complete hybrid.
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::BLYP, XCType::PBE0,
          XCType::Custom, static_cast<XCType>(-1)}) {
        EXPECT_FALSE(is_pbe_family(type)) << static_cast<int>(type);
    }
}

TEST(XcFunctional, PbeParametersRejectsOtherFunctionals) {
    // Device PBE-family admission must never silently accept a hybrid as pure PBE.
    for (const auto type :
         {XCType::LSDA, XCType::PADE, XCType::BLYP, XCType::PBE0,
          XCType::Custom, static_cast<XCType>(-1)}) {
        EXPECT_THROW((void)pbe_parameters(type), std::invalid_argument)
            << static_cast<int>(type);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: density cutoff (all functionals)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcReturnsZeroBelowDensityCutoff) {
    // Below ρ_min = 1e-12, all outputs are zero.
    for (const auto type : {XCType::LSDA, XCType::PADE, XCType::PZ81}) {
        auto out = evaluate_xc(type, 1e-14, 1e-14);
        EXPECT_EQ(out.energy_density, 0.0) << static_cast<int>(type);
        EXPECT_EQ(out.vrho_alpha, 0.0) << static_cast<int>(type);
        EXPECT_EQ(out.vrho_beta, 0.0) << static_cast<int>(type);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: LSDA (Slater exchange + VWN5 correlation)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPz81UsesOriginalFitsAndFiniteSpinLimits) {
    constexpr auto type = XCType::PZ81;
    EXPECT_FALSE(is_gga(type));
    EXPECT_EQ(hybrid_exchange_fraction(type), 0);
    EXPECT_EQ(hybrid_pt2_fraction(type), 0);
    // Original PZ81 Table XII. The rational fit includes r_s = 1.
    for (double r : {.5, 1., 2.}) {
        const double n = .75 / std::acos(-1.) / (r * r * r);
        const double ex = -.75 * std::cbrt(3 * n / std::acos(-1.));
        const double p =
            r < 1 ? (.0311 + .002 * r) * std::log(r) - .048 - .0116 * r
                  : -.1423 / (1 + 1.0529 * std::sqrt(r) + .3334 * r);
        const double q =
            r < 1 ? (.01555 + .0007 * r) * std::log(r) - .0269 - .0048 * r
                  : -.0843 / (1 + 1.3981 * std::sqrt(r) + .2611 * r);
        const auto closed = evaluate_xc(type, n / 2, n / 2);
        EXPECT_NEAR(closed.energy_density / n, ex + p, 1e-14);
        EXPECT_EQ(closed.vrho_alpha, closed.vrho_beta);
        const auto edge = evaluate_xc(type, n, 0);
        EXPECT_NEAR(edge.energy_density / n, std::cbrt(2.) * ex + q, 1e-14);
        EXPECT_NEAR(edge.vrho_alpha - edge.vrho_beta,
                    4. / 3 * std::cbrt(2.)
                        * (ex + (q - p) / (std::cbrt(2.) - 1)),
                    1e-13);
        for (double b : {0., 1e-20 * n, .3 * n}) {
            const auto up = evaluate_xc(type, n - b, b);
            const auto down = evaluate_xc(type, b, n - b);
            EXPECT_EQ(up.energy_density, down.energy_density);
            EXPECT_EQ(up.vrho_alpha, down.vrho_beta);
            EXPECT_EQ(up.vrho_beta, down.vrho_alpha);
            if (b < 1e-19 * n)
                EXPECT_NEAR(up.vrho_beta, edge.vrho_beta, 1e-6);
            if (r != 1) {
                const double h = n * 1e-5;
                EXPECT_NEAR(up.vrho_alpha,
                            (evaluate_xc(type, n - b + h, b).energy_density
                             - evaluate_xc(type, n - b - h, b).energy_density)
                                / (2 * h),
                            1e-9);
            }
        }
    }
}

TEST(XcFunctional, EvaluateXcLsdaMatchesSlaterPlusVwn5Unpolarized) {
    // LSDA f_xc == independent Slater + VWN5 over a log-spaced sweep plus the
    // intermediate densities 0.5 and 5.
    for (double rho :
         {1e-4, 1e-3, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0, 1000.0}) {
        double rho_a = rho / 2, rho_b = rho / 2;
        auto slater = SlaterRef::compute(rho_a, rho_b);
        double ec = vwn5_ec(rho_a, rho_b);
        double f_ref = slater.energy_density + (rho_a + rho_b) * ec;

        auto out = evaluate_xc(XCType::LSDA, rho_a, rho_b);
        EXPECT_NEAR(out.energy_density, f_ref, rho * 1e-6)
            << "LSDA f_xc mismatch at rho=" << rho
            << " (exchange=" << slater.energy_density << " corr=" << ec << ")";
    }
}

TEST(XcFunctional, EvaluateXcLsdaMatchesSlaterPlusVwn5SpinPolarized) {
    // Non-zero magnetization ζ = (ρ_α - ρ_β) / ρ.
    struct TestPoint {
        double rho_a, rho_b;
    };
    TestPoint points[] = {
        {0.3, 0.2},   // ζ = 0.2
        {0.4, 0.1},   // ζ = 0.6
        {0.49, 0.01}, // ζ = 0.96 (nearly fully polarized)
        {1.0, 0.5},   // larger density, ζ = 1/3
    };
    for (auto [ra, rb] : points) {
        auto slater = SlaterRef::compute(ra, rb);
        double ec = vwn5_ec(ra, rb);
        double f_ref = slater.energy_density + (ra + rb) * ec;

        auto out = evaluate_xc(XCType::LSDA, ra, rb);
        EXPECT_NEAR(out.energy_density, f_ref, (ra + rb) * 1e-6)
            << "LSDA spin-polarized mismatch at rho_a=" << ra
            << " rho_b=" << rb;
    }
}

TEST(XcFunctional, EvaluateXcLsdaClosedShellPotentialsAreEqual) {
    // For ρ_α = ρ_β the potential must be the same for both spins.
    for (double rho : {0.01, 0.1, 1.0, 10.0}) {
        auto out = evaluate_xc(XCType::LSDA, rho / 2, rho / 2);
        EXPECT_NEAR(out.vrho_alpha, out.vrho_beta, 1e-10)
            << "alpha/beta potentials differ at rho=" << rho;
    }
    auto out = evaluate_xc(XCType::LSDA, 0.3, 0.3);
    EXPECT_NEAR(out.vrho_alpha, out.vrho_beta, 1e-10);
}

TEST(XcFunctional, EvaluateXcLsdaFullyPolarizedLowersEnergyAndStaysFinite) {
    // E_x[ρ, 0] is 2^{1/3} times more negative per electron than E_x[ρ/2, ρ/2].
    double rho = 0.5;
    auto closed = evaluate_xc(XCType::LSDA, rho / 2, rho / 2);
    auto polar = evaluate_xc(XCType::LSDA, rho, 1e-13);
    EXPECT_LT(polar.energy_density, closed.energy_density);

    // ρ_β = 0 exactly must not produce NaN in any channel.
    auto out = evaluate_xc(XCType::LSDA, 0.5, 0.0);
    EXPECT_FALSE(std::isnan(out.energy_density));
    EXPECT_FALSE(std::isnan(out.vrho_alpha));
    EXPECT_FALSE(std::isnan(out.vrho_beta));
}

TEST(XcFunctional, EvaluateXcLsdaPotentialStaysNearSlaterPotential) {
    // Slater potential v_x^α = -(4/3) C_x_spin ρ_α^{1/3}; the VWN5 correction
    // is at most half of it at these densities.
    for (double rho_a : {0.1, 0.5, 1.0, 5.0}) {
        double rho_b = rho_a;
        auto ref = SlaterRef::compute(rho_a, rho_b);
        auto out = evaluate_xc(XCType::LSDA, rho_a, rho_b);

        double vrho = out.vrho_alpha;
        double correction_fraction = std::abs((vrho - ref.vrho_a) / ref.vrho_a);
        EXPECT_LT(correction_fraction, 0.5)
            << "VWN5 potential correction too large at rho_a=" << rho_a
            << " (vrho=" << vrho << ", slater=" << ref.vrho_a << ")";
    }
}

TEST(XcFunctional, EvaluateXcLsdaPotentialMatchesFiniteDifference) {
    // vrho_α ≈ d(ρ ε_xc)/dρ_α via central finite difference (h = 1e-3).
    double rho_a = 0.3, rho_b = 0.3;
    double h = 1e-3;

    double e_fwd = evaluate_xc(XCType::LSDA, rho_a + h, rho_b).energy_density;
    double e_bwd = evaluate_xc(XCType::LSDA, rho_a - h, rho_b).energy_density;
    double vrho_fd = (e_fwd - e_bwd) / (2.0 * h);

    double vrho = evaluate_xc(XCType::LSDA, rho_a, rho_b).vrho_alpha;
    EXPECT_NEAR(vrho, vrho_fd, 0.02)
        << "LSDA potential finite-difference mismatch"
        << " (analytic=" << vrho << " fd=" << vrho_fd << ")";
}

TEST(XcFunctional, EvaluateXcLsdaLeavesSigmaDerivativesZero) {
    auto lda = evaluate_xc(XCType::LSDA, 0.3, 0.3);
    EXPECT_EQ(lda.vsigma_aa, 0.0);
    EXPECT_EQ(lda.vsigma_ab, 0.0);
    EXPECT_EQ(lda.vsigma_bb, 0.0);
}

TEST(XcFunctional, EvaluateXcLsdaStaysFiniteAcrossDensities) {
    for (double rho : {1e-11, 1e-6, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0}) {
        auto lda = evaluate_xc(XCType::LSDA, rho / 2, rho / 2);
        EXPECT_FALSE(std::isnan(lda.energy_density)) << "NaN at rho=" << rho;
        EXPECT_FALSE(std::isinf(lda.energy_density)) << "Inf at rho=" << rho;
    }
    // Just above the cutoff every channel is still a number.
    auto out = evaluate_xc(XCType::LSDA, 1e-11, 1e-11);
    EXPECT_FALSE(std::isnan(out.energy_density));
    EXPECT_FALSE(std::isnan(out.vrho_alpha));
    EXPECT_FALSE(std::isnan(out.vrho_beta));
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: PBE family and optB88-vdW
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPbeSelectsActiveSideAtDensityCutoffs) {
    for (double a : {0., std::nextafter(1e-12, 0.)}) {
        const auto p = evaluate_xc(XCType::PBE, a, 0., .02, 0., 0.);
        for (double x : {p.energy_density, p.vrho_alpha, p.vrho_beta,
                         p.vsigma_aa, p.vsigma_ab, p.vsigma_bb})
            EXPECT_EQ(x, 0.);
    }
    EXPECT_LT(evaluate_xc(XCType::PBE, 1e-12, 0.).energy_density, 0.);
    for (double b :
         {0., std::nextafter(5e-13, 0.), 5e-13, std::nextafter(5e-13, 1.)}) {
        const auto p = evaluate_xc(XCType::PBE, .2, b, .02, 0., 0.);
        const auto q = evaluate_xc(XCType::PBE, b, .2, 0., 0., .02);
        EXPECT_NEAR(p.energy_density, q.energy_density, 1e-12);
        EXPECT_NEAR(p.vrho_alpha, q.vrho_beta, 1e-12);
        EXPECT_NEAR(p.vrho_beta, q.vrho_alpha, 1e-12);
        EXPECT_NEAR(p.vsigma_aa, q.vsigma_bb, 1e-12);
        EXPECT_NEAR(p.vsigma_ab, q.vsigma_ab, 1e-12);
        EXPECT_DOUBLE_EQ(p.vsigma_bb, q.vsigma_aa);
        // Correlation depends only on aa + 2 ab + bb.
        if (b < 5e-13)
            EXPECT_EQ(p.vsigma_bb, .5 * p.vsigma_ab);
        else
            EXPECT_LT(p.vsigma_bb, 0.);
    }
}

TEST(XcFunctional, EvaluateXcUsesQePw92OnlyOnRequest) {
    // QE 7.6 XClib pw(rs=2, iflag=1), Ha per electron.
    constexpr double rho = 3.0 / (32.0 * kPi);
    const auto exchange = SlaterRef::compute(rho / 2, rho / 2);
    const auto qe = evaluate_xc(XCType::PBE, rho / 2, rho / 2, 0, 0, 0, true);
    EXPECT_NEAR((qe.energy_density - exchange.energy_density) / rho,
                -0.044759590030785945, 1e-12);
    constexpr auto analytic = ATV::electronic::PbeEndpoint::Libxc722Analytic;
    EXPECT_EQ(
        evaluate_xc(XCType::PBE, rho, 0, 0, 0, 0, true, analytic).vrho_beta,
        evaluate_xc(XCType::PBE, rho, 0, 0, 0, 0, false, analytic).vrho_beta);
    const auto native = evaluate_xc(XCType::PBE, rho / 2, rho / 2);
    EXPECT_GT(std::abs(qe.energy_density - native.energy_density), 1e-10);
}

TEST(XcFunctional, EvaluateXcPbeAtZeroGradientStaysNearLsda) {
    // PBE with σ=0 has F_x = 1 and H = 0, but its LSDA base is PW92 while
    // LSDA mode uses VWN5: the two differ by O(1e-4 Ha), never by more than
    // ~mHa (PBE paper PRL 77, 3865; libxc XC_GGA_C_PBE).
    for (double rho : {0.01, 0.1, 0.5, 0.6, 1.0, 5.0}) {
        auto lda = evaluate_xc(XCType::LSDA, rho / 2, rho / 2);
        auto pbe = evaluate_xc(XCType::PBE, rho / 2, rho / 2, 0, 0, 0);

        EXPECT_LT(pbe.energy_density, 0.0)
            << "PBE f_xc should be negative at rho=" << rho;
        EXPECT_LT(lda.energy_density, 0.0)
            << "LSDA f_xc should be negative at rho=" << rho;
        EXPECT_LT(std::abs(pbe.energy_density - lda.energy_density), rho * 5e-3)
            << "PBE(PW92) vs LSDA(VWN5) should differ by < 5 mHa at rho="
            << rho;
    }
}

TEST(XcFunctional, EvaluateXcPbeDiffersFromLsdaAtFiniteGradient) {
    double rho = 0.3;
    double sigma = 0.1;
    auto lda = evaluate_xc(XCType::LSDA, rho, rho, 0, 0, 0);
    auto pbe = evaluate_xc(XCType::PBE, rho, rho, sigma, 0, sigma);
    EXPECT_NE(pbe.energy_density, lda.energy_density)
        << "PBE with gradient must differ from LSDA";
}

TEST(XcFunctional, EvaluateXcPbeSigmaDerivativeIsNegative) {
    // Increasing the gradient makes exchange more negative: vsigma_aa < 0.
    auto pbe = evaluate_xc(XCType::PBE, 0.3, 0.3, 0.1, 0.05, 0.1);
    EXPECT_LT(pbe.vsigma_aa, 0.0) << "PBE exchange vsigma should be negative";
}

TEST(XcFunctional, EvaluateXcGgaClosedShellPotentialsAreSymmetric) {
    // ρ_α = ρ_β and σ_αα = σ_ββ: symmetric vrho and vsigma.
    struct Point {
        XCType type;
        double rho, sigma, sigma_ab, tol;
    };
    constexpr Point points[] = {
        {XCType::PBE, 0.3, 0.1, 0.05, 1e-8},
        {XCType::PBE, 0.5, 0.2, 0.1, 1e-12},
        {XCType::OptB88VdW, 0.25, 0.1, 0.05, 1e-12},
    };
    for (const auto& p : points) {
        auto out =
            evaluate_xc(p.type, p.rho, p.rho, p.sigma, p.sigma_ab, p.sigma);
        EXPECT_NEAR(out.vrho_alpha, out.vrho_beta, p.tol)
            << "closed-shell vrho must be symmetric, type="
            << static_cast<int>(p.type) << " rho=" << p.rho;
        EXPECT_NEAR(out.vsigma_aa, out.vsigma_bb, p.tol)
            << "closed-shell vsigma must be symmetric, type="
            << static_cast<int>(p.type) << " rho=" << p.rho;
    }
}

TEST(XcFunctional, EvaluateXcPbeVariantsMatchPbeAtZeroGradient) {
    // At σ=0, F_x=1 and H=0 → PBEsol, revPBE and RPBE share PBE's PW92 base.
    for (const auto type :
         {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE}) {
        for (double rho : {0.01, 0.1, 0.5, 2.0}) {
            auto pbe = evaluate_xc(XCType::PBE, rho / 2, rho / 2, 0, 0, 0);
            auto var = evaluate_xc(type, rho / 2, rho / 2, 0, 0, 0);
            EXPECT_NEAR(var.energy_density, pbe.energy_density, rho * 1e-12)
                << "type=" << static_cast<int>(type) << " rho=" << rho;
            EXPECT_NEAR(var.vrho_alpha, pbe.vrho_alpha, 1e-12)
                << "type=" << static_cast<int>(type) << " rho=" << rho;
            EXPECT_NEAR(var.vrho_beta, pbe.vrho_beta, 1e-12)
                << "type=" << static_cast<int>(type) << " rho=" << rho;
        }
    }
}

TEST(XcFunctional, EvaluateXcPbeVariantsDifferFromPbeAtFiniteGradient) {
    // PBEsol: μ = 10/81; revPBE: κ = 1.245; RPBE: exponential F_x.
    auto pbe = evaluate_xc(XCType::PBE, 0.3, 0.3, 0.2, 0.1, 0.2);
    for (const auto type :
         {XCType::PBEsol, XCType::RevPBE, XCType::RPBE, XCType::PW86PBE}) {
        auto var = evaluate_xc(type, 0.3, 0.3, 0.2, 0.1, 0.2);
        EXPECT_GT(std::abs(var.energy_density - pbe.energy_density), 1e-8)
            << static_cast<int>(type);
        EXPECT_TRUE(std::isfinite(var.energy_density))
            << static_cast<int>(type);
        EXPECT_TRUE(std::isfinite(var.vsigma_aa)) << static_cast<int>(type);
    }
}

TEST(XcFunctional, EvaluateXcRpbeDiffersFromRevPbeAtFiniteGradient) {
    // RPBE ≠ revPBE (different exchange form / κ).
    auto rev = evaluate_xc(XCType::RevPBE, 0.3, 0.3, 0.2, 0.1, 0.2);
    auto rpbe = evaluate_xc(XCType::RPBE, 0.3, 0.3, 0.2, 0.1, 0.2);
    EXPECT_GT(std::abs(rpbe.energy_density - rev.energy_density), 1e-8);
}

TEST(XcFunctional, EvaluateXcPbeFamilyDerivativesMatchFiniteDifference) {
    // Vary each physical input independently. Mixed-sign sigma_ab and
    // unequal spin densities exercise exchange and correlation derivatives,
    // including PBEsol's changed beta and RPBE's exponential enhancement.
    const std::array<std::array<double, 5>, 3> samples = {{
        {0.3, 0.1, 0.2, -0.05, 0.12},
        {0.02, 0.4, 0.003, 0.0005, 0.05},
        {2.0, 1.0, 0.8, 0.2, 0.3},
    }};
    for (const auto type : {XCType::PBE, XCType::PBEsol, XCType::RevPBE,
                            XCType::RPBE, XCType::PW86PBE}) {
        for (const auto& sample : samples) {
            const auto evaluate = [type](const auto& input) {
                return evaluate_xc(type, input[0], input[1], input[2], input[3],
                                   input[4]);
            };
            const auto point = evaluate(sample);
            const std::array<double, 5> derivatives = {
                point.vrho_alpha, point.vrho_beta, point.vsigma_aa,
                point.vsigma_ab, point.vsigma_bb};
            for (std::size_t axis = 0; axis < sample.size(); ++axis) {
                auto plus = sample, minus = sample;
                const double step =
                    1e-6 * std::max(1.0, std::abs(sample[axis]));
                plus[axis] += step;
                minus[axis] -= step;
                const double numerical = (evaluate(plus).energy_density
                                          - evaluate(minus).energy_density)
                                         / (2.0 * step);
                EXPECT_NEAR(derivatives[axis], numerical,
                            3e-8 * std::max(1.0, std::abs(numerical)))
                    << "functional=" << static_cast<int>(type)
                    << "rho_a=" << sample[0] << " rho_b=" << sample[1]
                    << " input axis=" << axis;
            }
        }
    }
}

TEST(XcFunctional, EvaluateXcOptB88VdWDiffersFromBlypAndPbeAtFiniteGradient) {
    // optB88 beta/gamma != B88; pure OptB88VdW uses PW92, not LYP.
    auto blyp = evaluate_xc(XCType::BLYP, 0.3, 0.3, 0.2, 0.1, 0.2);
    auto pbe = evaluate_xc(XCType::PBE, 0.3, 0.3, 0.2, 0.1, 0.2);
    auto opt = evaluate_xc(XCType::OptB88VdW, 0.3, 0.3, 0.2, 0.1, 0.2);
    EXPECT_GT(std::abs(opt.energy_density - blyp.energy_density), 1e-6);
    EXPECT_GT(std::abs(opt.energy_density - pbe.energy_density), 1e-6);
    EXPECT_TRUE(std::isfinite(opt.energy_density));
    EXPECT_TRUE(std::isfinite(opt.vsigma_aa));
    EXPECT_NEAR(opt.vsigma_ab, 0.0, 1e-15); // LDA-C only
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: GTH Padé LDA (CP2K-native, no libxc oracle)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcPadePotentialMatchesFiniteDifference) {
    // Potential == d(ρ ε_xc)/dρ_σ via central finite difference.
    for (const auto& pt : kPadePoints) {
        const double scale = pt.ra + pt.rb;
        const double h = 1.0e-6 * scale;

        const double dEa = (pade_energy_density(pt.ra + h, pt.rb)
                            - pade_energy_density(pt.ra - h, pt.rb))
                           / (2.0 * h);
        const double dEb = (pade_energy_density(pt.ra, pt.rb + h)
                            - pade_energy_density(pt.ra, pt.rb - h))
                           / (2.0 * h);

        XCOutput xc = evaluate_xc(XCType::PADE, pt.ra, pt.rb);
        EXPECT_NEAR(xc.vrho_alpha, dEa, 1e-5 * std::max(1.0, std::abs(dEa)))
            << "vrho_alpha vs FD at " << pt.label;
        EXPECT_NEAR(xc.vrho_beta, dEb, 1e-5 * std::max(1.0, std::abs(dEb)))
            << "vrho_beta vs FD at " << pt.label;
    }
}

TEST(XcFunctional, EvaluateXcPadeIsSpinSwapSymmetric) {
    // Equal spins give equal potentials.
    for (double rho : {0.1, 1.0, 10.0}) {
        XCOutput xc = evaluate_xc(XCType::PADE, 0.5 * rho, 0.5 * rho);
        EXPECT_DOUBLE_EQ(xc.vrho_alpha, xc.vrho_beta);
    }
    // Spin swap leaves exc invariant and swaps the potentials.
    XCOutput ab = evaluate_xc(XCType::PADE, 0.8, 0.2);
    XCOutput ba = evaluate_xc(XCType::PADE, 0.2, 0.8);
    EXPECT_DOUBLE_EQ(ab.energy_density, ba.energy_density);
    EXPECT_DOUBLE_EQ(ab.vrho_alpha, ba.vrho_beta);
    EXPECT_DOUBLE_EQ(ab.vrho_beta, ba.vrho_alpha);
}

TEST(XcFunctional, EvaluateXcPadeEnergyMatchesPadeFormula) {
    // Unpolarized rho=1 => x=0 => paramagnetic coefficients only.
    const double rs = std::cbrt(3.0 / (4.0 * M_PI)); // rho_total = 1
    const double a0 = 0.4581652932831429, a1 = 0.2217058676663745e+1,
                 a2 = 0.7405551735357053, a3 = 0.1968227878617998e-1;
    const double b1 = 1.0, b2 = 0.4504130959426697e+1,
                 b3 = 0.1110667363742916e+1, b4 = 0.2359291751427506e-1;
    const double p = a0 + (a1 + (a2 + a3 * rs) * rs) * rs;
    const double q = (b1 + (b2 + (b3 + b4 * rs) * rs) * rs) * rs;
    const double expected = -p / q;

    EXPECT_NEAR(evaluate_xc(XCType::PADE, 0.5, 0.5).energy_density, expected,
                1e-12);
    // Coarse literal guard so a shared constant error is still caught.
    EXPECT_NEAR(evaluate_xc(XCType::PADE, 0.5, 0.5).energy_density, -0.8097,
                2e-3);
}

// ═════════════════════════════════════════════════════════════════════════
// evaluate_xc: CAM-B3LYP (pins: PySCF / libxc ID 433, oracle/cam_b3lyp_pins.h)
// ═════════════════════════════════════════════════════════════════════════

TEST(XcFunctional, EvaluateXcCamB3lypMatchesLibxcPins) {
    // Preserve the historical normal-domain reference independently.
    for (const auto& [x, pin] : cam_b3lyp_pin::points)
        atv_test::xc::compare_pin(
            evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]), pin,
            "historical CAM", x[0] + x[1]);
    for (const auto& p : cam_extremes::points) {
        const auto& x = p.input;
        SCOPED_TRACE(::testing::PrintToString(x));
        atv_test::xc::compare_pin(
            evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]), p.cam,
            "CAM", x[0] + x[1]);
    }
}

TEST(XcFunctional, EvaluateXcCamB3lypIsSpinSwapSymmetric) {
    // Including points with one empty spin channel.
    for (const auto& p : cam_extremes::points) {
        const auto& x = p.input;
        const auto a =
            evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]);
        const auto b =
            evaluate_xc(XCType::CAMB3LYP, x[1], x[0], x[4], x[3], x[2]);
        const std::array<double, 6> first = {a.energy_density, a.vrho_alpha,
                                             a.vrho_beta,      a.vsigma_aa,
                                             a.vsigma_ab,      a.vsigma_bb};
        const std::array<double, 6> swapped = {b.energy_density, b.vrho_beta,
                                               b.vrho_alpha,     b.vsigma_bb,
                                               b.vsigma_ab,      b.vsigma_aa};
        for (std::size_t k = 0; k < first.size(); ++k)
            EXPECT_NEAR(first[k], swapped[k],
                        1e-12 * std::max(1.0, std::abs(first[k])));
    }
}

TEST(XcFunctional, EvaluateXcCamB3lypDerivativesMatchFiniteDifference) {
    // Auxiliary variational identity, alongside the genuine libxc pins.
    for (auto x : {std::array{0.3, 0.2, 0.02, 0.001, 0.01},
                   std::array{5e-5, 3e-5, 1e-10, 2e-11, 1e-10}}) {
        const auto out =
            evaluate_xc(XCType::CAMB3LYP, x[0], x[1], x[2], x[3], x[4]);
        const std::array<double, 5> derivative = {out.vrho_alpha, out.vrho_beta,
                                                  out.vsigma_aa, out.vsigma_ab,
                                                  out.vsigma_bb};
        for (std::size_t k = 0; k < x.size(); ++k) {
            auto xp = x, xm = x;
            const double h = x[k] * 1e-5;
            xp[k] += h;
            xm[k] -= h;
            const auto p = evaluate_xc(XCType::CAMB3LYP, xp[0], xp[1], xp[2],
                                       xp[3], xp[4]);
            const auto m = evaluate_xc(XCType::CAMB3LYP, xm[0], xm[1], xm[2],
                                       xm[3], xm[4]);
            EXPECT_NEAR((p.energy_density - m.energy_density) / (2 * h),
                        derivative[k],
                        2e-7 * std::max(1.0, std::abs(derivative[k])))
                << "variable=" << k;
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// BuiltinXc
// ═════════════════════════════════════════════════════════════════════════

TEST(BuiltinXc, EvaluateBatchRestrictedLsdaMatchesLibxcAtVacuumBoundary) {
    // PySCF 2.15.1 / libxc 7.2.2, regressions/scf/rks/water_lsda.json.
    using namespace ATV::electronic;
    std::array<double, 5> half{5e-17, 5e-16, 5e-15, 0.005, 0.25};
    const double energy[] = {0, -6.612341540046649e-21, -3.009057492787764e-19,
                             -0.001967628529542297, -0.3260442506571605};
    const double potential[] = {0, -8.805361364697336e-06,
                                -4.008572357053007e-05, -0.25602954003680467,
                                -0.8555796894483217};
    XcBatch in;
    in.spin = XcSpin::Restricted;
    in.rho_alpha = in.rho_beta = half;
    std::array<double, 5> e{}, va{}, vb{};
    XcOutput out{e, va, vb};
    BuiltinXc(XCType::LSDA).evaluate(in, XcOrder::First, out);
    for (std::size_t i = 0; i < half.size(); ++i) {
        EXPECT_NEAR(e[i], energy[i], 1e-12);
        EXPECT_NEAR(va[i], potential[i], 1e-12);
        EXPECT_EQ(va[i], vb[i]);
    }
}

TEST(BuiltinXc, IngredientsPw92UsesOnlyDensity) {
    EXPECT_EQ(BuiltinXc(XCType::PW92).ingredients(),
              ATV::electronic::XcIngredients::Rho);
}

TEST(XcFunctional, EvaluateXcPw92IgnoresGradients) {
    const auto p = evaluate_xc(XCType::PW92, 0.4, 0.1, 0.2, 0.1, 0.3);
    EXPECT_NEAR(p.energy_density, -0.028582306367624582, 1e-12);
    EXPECT_EQ(p.vsigma_aa, 0);
    EXPECT_EQ(p.vsigma_ab, 0);
    EXPECT_EQ(p.vsigma_bb, 0);
}

TEST(BuiltinXc, EvaluateBatchPw92MatchesLibxcAcrossSpinAndDensityLimits) {
    using namespace ATV::electronic;
    // PySCF 2.15.1 / LibXC 7.2.2, regressions/scf/pw92/pins.jsonl.
    struct Pin {
        XcSpin spin;
        double a, b, e, va, vb;
    };
    const Pin pins[] = {
        {XcSpin::Restricted, 0.3, 0.3, -0.04021917961277862,
         -0.07509344888750319, -0.07509344888750319},
        {XcSpin::Restricted, 0.0, 0.0, 0.0, 0.0, 0.0},
        {XcSpin::Restricted, 4.999999999999999e-16, 4.999999999999999e-16, 0.0,
         0.0, 0.0},
        {XcSpin::Restricted, 5e-16, 5e-16, -6.896026162869543e-21,
         -9.179473475881279e-06, -9.179473475881279e-06},
        {XcSpin::Restricted, 5.000000000000001e-16, 5.000000000000001e-16,
         -6.896026162869546e-21, -9.179473475881282e-06,
         -9.179473475881282e-06},
        {XcSpin::Restricted, 7.5e-16, 7.5e-16, -1.1830008401090396e-20,
         -1.0496938912339802e-05, -1.0496938912339802e-05},
        {XcSpin::Collinear, 0.3, 0.3, -0.04021917961277862,
         -0.07509344888750319, -0.07509344888750319},
        {XcSpin::Collinear, 0.4, 0.1, -0.028582306367624582,
         -0.051945158062609645, -0.11333145053042877},
        {XcSpin::Collinear, 0.1, 0.4, -0.028582306367624582,
         -0.11333145053042877, -0.051945158062609645},
        {XcSpin::Collinear, 0.5, 0, -0.017276963266600064, -0.03863420339027736,
         -0.28238763638495806},
        {XcSpin::Collinear, 0, 0.5, -0.017276963266600064, -0.28238763638495806,
         -0.03863420339027736},
        {XcSpin::Collinear, 100, 0, -5.836953662498222, -0.06317991381619875,
         -0.5158049069839522},
        {XcSpin::Collinear, 0, 100, -5.836953662498222, -0.5158049069839522,
         -0.06317991381619875},
        {XcSpin::Collinear, 0, 0, 0.0, 0.0, 0.0},
        {XcSpin::Collinear, 1e-15, 0, -8.674368527038774e-21,
         -1.154434230228021e-05, -1.154434230228021e-05},
        {XcSpin::Collinear, 1e-13, 1e-13, -7.916227219139922e-18,
         -5.256556101421853e-05, -5.256556101421853e-05},
    };
    const BuiltinXc functional(XCType::PW92);
    for (auto p : pins) {
        SCOPED_TRACE(::testing::Message() << p.a << ", " << p.b);
        XcBatch in;
        in.spin = p.spin;
        in.rho_alpha = {&p.a, 1};
        in.rho_beta = {&p.b, 1};
        std::array<double, 1> e{}, va{}, vb{};
        XcOutput out{e, va, vb};
        functional.evaluate(in, XcOrder::First, out);
        EXPECT_NEAR(e[0], p.e, 1e-12);
        EXPECT_NEAR(va[0], p.va, 1e-12);
        EXPECT_NEAR(vb[0], p.vb, 1e-12);
    }
}

TEST(BuiltinXc, EvaluateBatchOptB88MatchesOriginalPwLibxc) {
    using namespace ATV::electronic;
    // PySCF 2.15.1 / LibXC 7.2.2, regressions/scf/optb88-molecular.
    struct Pin {
        double a, b, ga, gb, e, va, vb, saa, sab, sbb;
    };
    const Pin pins[] = {
        {0.3, 0.3, 0, 0, -0.41397393289971524, -0.905659567302918,
         -0.905659567302918, -0.016773695003837623, 0.0, -0.016773695003837623},
        {0.3, 0.3, 0.1, 0.1, -0.4143075341424559, -0.9049262173524049,
         -0.9049262173524049, -0.016590218011788976, 0.0,
         -0.016590218011788976},
        {0.4, 0.1, 0.2, -0.1, -0.34714714077772413, -0.9646212782850198,
         -0.6812479077505523, -0.011208300175201889, 0.0, -0.06358000189255554},
        {0.1, 0.4, -0.1, 0.2, -0.34714714077772413, -0.6812479077505523,
         -0.9646212782850198, -0.06358000189255554, 0.0, -0.011208300175201889},
        {0.5, 0, 0.1, 0, -0.38664110608406593, -1.0231538599211056,
         -0.28238763638495806, -0.008463580920299826, 0.0, 0.0},
        {1e-16, 1e-16, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    BuiltinXc functional(XCType::OptB88VdW);
    for (auto p : pins) {
        XcBatch in;
        in.spin = p.a == p.b ? XcSpin::Restricted : XcSpin::Collinear;
        in.rho_alpha = {&p.a, 1};
        in.rho_beta = {&p.b, 1};
        double aa = p.ga * p.ga, ab = p.ga * p.gb, bb = p.gb * p.gb;
        in.sigma_aa = {&aa, 1};
        in.sigma_ab = {&ab, 1};
        in.sigma_bb = {&bb, 1};
        std::array<double, 1> e{}, va{}, vb{}, sa{}, sab{}, sb{}, energy{};
        XcOutput out{e, va, vb, sa, sab, sb};
        functional.evaluate(in, XcOrder::First, out);
        XcOutput only{energy};
        functional.evaluate(in, XcOrder::Energy, only);
        EXPECT_DOUBLE_EQ(e[0], energy[0]);
        EXPECT_NEAR(e[0], p.e, 1e-12);
        EXPECT_NEAR(va[0], p.va, 1e-12);
        EXPECT_NEAR(vb[0], p.vb, 1e-12);
        EXPECT_NEAR(sa[0], p.saa, 1e-12);
        EXPECT_NEAR(sab[0], p.sab, 1e-12);
        EXPECT_NEAR(sb[0], p.sbb, 1e-12);
    }
}

TEST(BuiltinXc, EvaluateBatchMatchesEvaluateXc) {
    using namespace ATV::electronic;
    std::array<double, 4> a{0.3, 0.7, 1.0, 0.0}, b{0.2, 0.1, 0.0, 0.0};
    std::array<double, 4> aa{0.1, 0.2, 0.3, 0.0}, ab{0.02, 0.01, 0, 0},
        bb{0.04, 0.03, 0, 0};
    for (auto type : {XCType::LSDA, XCType::PBE, XCType::PW86PBE, XCType::BLYP,
                      XCType::B3LYP}) {
        BuiltinXc functional(type);
        XcBatch in;
        in.rho_alpha = a;
        in.rho_beta = b;
        in.sigma_aa = aa;
        in.sigma_ab = ab;
        in.sigma_bb = bb;
        std::array<double, 4> e{}, va{}, vb{}, sa{}, sab{}, sb{};
        XcOutput out{e, va, vb, sa, sab, sb};
        functional.evaluate(in, XcOrder::First, out);
        std::array<double, 4> energy_only{};
        XcOutput energy_output;
        energy_output.energy_density = energy_only;
        functional.evaluate(in, XcOrder::Energy, energy_output);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto ref = evaluate_xc(type, a[i], b[i], aa[i], ab[i], bb[i]);
            EXPECT_NEAR(e[i], ref.energy_density, 1e-12);
            EXPECT_DOUBLE_EQ(e[i], energy_only[i]);
            EXPECT_NEAR(va[i], ref.vrho_alpha, 1e-12);
            EXPECT_NEAR(vb[i], ref.vrho_beta, 1e-12);
            if (is_gga(type)) {
                EXPECT_NEAR(sa[i], ref.vsigma_aa, 1e-12);
                EXPECT_NEAR(sab[i], ref.vsigma_ab, 1e-12);
                EXPECT_NEAR(sb[i], ref.vsigma_bb, 1e-12);
            }
        }
    }
}

TEST(BuiltinXc, ConstructorRejectsCustomType) {
    EXPECT_THROW((BuiltinXc(XCType::Custom)), std::invalid_argument);
}

TEST(XcFunctional, EvaluateXcPw86PbeMatchesOriginalExchange) {
    // Subtract PBE at identical invariants to cancel the common correlation.
    // Evaluate unpolarized exchange directly in s (QE 7.6 PW86).
    const auto difference = [](double n, double g) {
        const double s =
            std::sqrt(g) / (6.18733545256027 * std::pow(n, 4.0 / 3));
        const double f = std::pow(1 + 1.296 * s * s + 14 * std::pow(s, 4)
                                      + 0.2 * std::pow(s, 6),
                                  1.0 / 15);
        const double pbe =
            1.804 - 0.804 / (1 + 0.2195149727645171 * s * s / 0.804);
        return -0.738558766382022 * std::pow(n, 4.0 / 3) * (f - pbe);
    };
    for (const double g : {0.01, 1.0, 1e6}) {
        const auto pw = evaluate_xc(XCType::PW86PBE, 0.2, 0.2, g, g, g);
        const auto pbe = evaluate_xc(XCType::PBE, 0.2, 0.2, g, g, g);
        EXPECT_NEAR(pw.energy_density - pbe.energy_density,
                    difference(0.4, 4 * g), 1e-12);
        EXPECT_EQ(pw.vsigma_ab, pbe.vsigma_ab);
        EXPECT_EQ(pw.vrho_alpha, pw.vrho_beta);
        EXPECT_EQ(pw.vsigma_aa, pw.vsigma_bb);
    }
}

TEST(XcFunctional, EvaluateXcPw86PbeMasksOnlyGradientCorrection) {
    for (double g : {0.0, 1e-20, 1.01e-20}) {
        const auto x = evaluate_xc(XCType::PW86PBE, 0.2, 0.2, g, g, g);
        const auto local = evaluate_xc(XCType::PBE, 0.2, 0.2, 0, 0, 0);
        EXPECT_NEAR(x.energy_density, local.energy_density, 1e-14);
        EXPECT_NEAR(x.vrho_alpha, local.vrho_alpha, 1e-14);
        const double exchange = x.vsigma_aa - 0.5 * x.vsigma_ab;
        if (g <= 1e-20)
            EXPECT_NEAR(exchange, 0.0, 1e-14);
        else
            EXPECT_LT(exchange, -1e-4);
    }
}

TEST(XcFunctional, EvaluateXcPw86PbePreservesSpinInterchangeAtEndpoints) {
    for (double b : {0.0, 5e-11, 0.07}) {
        const double bb = b * b;
        const auto x = evaluate_xc(XCType::PW86PBE, 0.3, b, 0.11, 0, bb);
        const auto y = evaluate_xc(XCType::PW86PBE, b, 0.3, bb, 0, 0.11);
        EXPECT_NEAR(x.energy_density, y.energy_density, 1e-12);
        EXPECT_NEAR(x.vrho_alpha, y.vrho_beta, 1e-12);
        EXPECT_NEAR(x.vrho_beta, y.vrho_alpha, 1e-12);
        EXPECT_NEAR(x.vsigma_aa, y.vsigma_bb, 1e-12);
        EXPECT_NEAR(x.vsigma_bb, y.vsigma_aa, 1e-12);
        EXPECT_NEAR(x.vsigma_ab, y.vsigma_ab, 1e-12);
        if (b <= 1e-10)
            EXPECT_NEAR(x.vsigma_bb, 0.5 * x.vsigma_ab, 1e-12);
    }
}

TEST(BuiltinXc, ConstructorSelectsPw86PbeGga) {
    using I = ATV::electronic::XcIngredients;
    const BuiltinXc functional(XCType::PW86PBE);
    EXPECT_EQ(functional.type(), XCType::PW86PBE);
    EXPECT_EQ(functional.ingredients(), I::Rho | I::Sigma);
}

TEST(XcFunctional, EvaluateXcLibxc722ScreensBeforeFlooringAndSwapsSpins) {
    using ATV::electronic::PbeEndpoint;
    constexpr auto analytic = PbeEndpoint::Libxc722Analytic;
    auto point = [&](double a, double b, double aa = 0, double bb = 0) {
        return evaluate_xc(XCType::PBE, a, b, aa, 0, bb, false, analytic);
    };
    constexpr double d = 1e-15;
    EXPECT_EQ(point(std::nextafter(d, 0.), 0).vsigma_ab, 0.);
    EXPECT_GT(point(d, 0).vsigma_ab, 0.);
    EXPECT_LT(point(std::nextafter(d, 1.), 0).energy_density, 0.);
    const auto x = point(.2, 0, .02), y = point(0, .2, 0, .02);
    EXPECT_NEAR(x.vrho_beta, 118.17896142791409, 1.18e-10);
    EXPECT_DOUBLE_EQ(x.vrho_beta, y.vrho_alpha);
    EXPECT_DOUBLE_EQ(x.vsigma_aa, y.vsigma_bb);
    EXPECT_DOUBLE_EQ(x.vsigma_ab, 2 * x.vsigma_bb);
    EXPECT_DOUBLE_EQ(
        evaluate_xc(XCType::PBE, .2, 0, .02).vrho_beta,
        evaluate_xc(XCType::PBE, .2, 0, .02, 0, 0, false, PbeEndpoint::Native)
            .vrho_beta);
}

TEST(XcFunctional, EvaluateXcRejectsUnsupportedEndpoint) {
    using ATV::electronic::PbeEndpoint;
    EXPECT_THROW(evaluate_xc(XCType::PBEsol, .2, 0, 0, 0, 0, false,
                             PbeEndpoint::Libxc722Analytic),
                 std::invalid_argument);
    EXPECT_THROW(evaluate_xc(XCType::PBE, .2, 0, 0, 0, 0, false,
                             static_cast<PbeEndpoint>(99)),
                 std::invalid_argument);
}

TEST(XcFunctional,
     EvaluateXcSlaterPw92AddsExchangeAndDifferentiatesSpinDensity) {
    constexpr auto type = XCType::SlaterPW92;
    EXPECT_FALSE(is_gga(type));
    EXPECT_EQ(hybrid_exchange_fraction(type), 0);
    EXPECT_EQ(hybrid_pt2_fraction(type), 0);
    EXPECT_EQ(evaluate_xc(type, 0, 0).energy_density, 0);
    constexpr double a = .4, h = 1e-6;
    for (double b : {0., .1, a}) {
        const auto p = evaluate_xc(type, a, b);
        const auto q = evaluate_xc(type, b, a);
        const auto c = evaluate_xc(XCType::PW92, a, b);
        const double x = -.75 * std::cbrt(6 / std::acos(-1.));
        EXPECT_NEAR(p.energy_density,
                    c.energy_density
                        + x * (a * std::cbrt(a) + b * std::cbrt(b)),
                    1e-14);
        EXPECT_EQ(p.energy_density, q.energy_density);
        EXPECT_EQ(p.vrho_alpha, q.vrho_beta);
        EXPECT_EQ(p.vrho_beta, q.vrho_alpha);
        EXPECT_NEAR(p.vrho_alpha,
                    (evaluate_xc(type, a + h, b).energy_density
                     - evaluate_xc(type, a - h, b).energy_density)
                        / (2 * h),
                    1e-9);
    }
}
