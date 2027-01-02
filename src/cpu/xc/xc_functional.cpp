/// @file cpu/xc/xc_functional.cpp
/// @brief LSDA (Slater + VWN5), PBE GGA, and VWN-RPA exchange-correlation
///        functionals. All formulas use atomic units (Hartree, Bohr).
///
/// LSDA: Dirac-Slater exchange + VWN5 correlation (Vosko-Wilk-Nusair
/// 1980, parameterization V). PBE: Perdew-Burke-Ernzerhof GGA. VWN-RPA:
/// RPA-parametrized VWN LDA correlation, the LDA correlation component of
/// B3LYP. The B88 / LYP GGA building blocks live in the sibling translation
/// unit xc_gga.cpp.

#include "atomiverse/cpu/xc/xc_functional.h"

#include "m06_2x.h"
#include "wb97m/kernel.h"
#include "wb97x.h"

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/xc/internal/pade.h"
#include "atomiverse/cpu/xc/xc_internal.h"
#include "atomiverse/electronic/internal/pbe_low_density.h"
#include "atomiverse/electronic/pz81.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <stdexcept>
#include <xsimd/xsimd.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace ATV::cpu::xc
{

namespace
{

// ── Constants ────────────────────────────────────────────────────────────

constexpr double kRhoMin = electronic::internal::kXcVacuumDensity;
constexpr double kSpinDensMin = electronic::internal::kSpinDensityFloor;
// Slater exchange constant: C_x = (3/4)(3/π)^{1/3}
constexpr double kCx = electronic::internal::kSlaterExchange;

using electronic::internal::VwnChannel;

// ── VWN-RPA parameters ────────────────────────────────────────────────
// Same Pade form as VWN5, RPA (A, x0, b, c).
constexpr VwnChannel kVWN_RPA_P = {0.0310907, -0.409286, 13.0720, 42.7198};
constexpr VwnChannel kVWN_RPA_F = {0.01554535, -0.743294, 20.1231, 101.578};

// ── Spin interpolation function f(ζ) ────────────────────────────────────

// f(ζ) = [(1+ζ)^{4/3} + (1-ζ)^{4/3} - 2] / [2(2^{1/3} - 1)],
// f''(0) = 4 / (9 * (2^{1/3} - 1)); both shared with VWN5.
constexpr double kFppZero = electronic::internal::kSpinInterpolationCurvature;

// Reuse only roots with identical arguments within one point. In particular,
// keeping the actual 1 +/- zeta arguments retains their rounding at extreme
// polarization; cross-scale density identities can amplify roundoff when
// exchange and correlation gradient derivatives nearly cancel.
struct DensityPowers
{
    double alpha, beta;
    double alpha13, beta13;
    DensityPowers(double a, double b)
        : alpha(a), beta(b), alpha13(std::cbrt(a)), beta13(a == b ? alpha13 : std::cbrt(b))
    {
    }
};

struct SpinPowers
{
    double zeta, za, zb, a13, b13;
    explicit SpinPowers(double z) : SpinPowers(z, 1 + z, 1 - z) {}
    SpinPowers(double z, double plus, double minus) : zeta(z), za(plus), zb(minus)
    {
        if (z == 0)
        {
            // Exact equal inputs retain exactly zero interpolation weights.
            a13 = b13 = 1;
        }
        else
        {
            a13 = std::cbrt(za);
            b13 = std::cbrt(zb);
        }
    }
    void interpolation(double& f, double& df) const
    {
        electronic::internal::spin_interpolation(za, zb, a13, b13, f, df);
    }
};

// f(zeta) - f(1) near full polarization. Use the minority fraction q
// and log_majority = log1p(-q) to avoid subtracting two nearly equal
// spin powers. The epsilon floor applies to the empty reference spin too.
double spin_interpolation_difference(double q, double log_majority)
{
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double minority = std::max(2 * q, eps);
    return (2 * electronic::internal::kCubeRootTwo * std::expm1((4.0 / 3) * log_majority) +
            minority * std::cbrt(minority) - eps * std::cbrt(eps)) /
           electronic::internal::kSpinInterpolationDenominator;
}

// ── Slater exchange ─────────────────────────────────────────────────────

// Spin-polarized Slater exchange:
//   ε_x = -2^{1/3} C_x [ρ_α^{4/3} + ρ_β^{4/3}] / ρ
//   v_x^σ = -(3/π)^{1/3} 2^{1/3} ρ_σ^{1/3}  (= -(6/π)^{1/3} ρ_σ^{1/3} * (4/3) ... )
//
// Actually, the standard form:
//   E_x = -C_x_spin * ∫ [ρ_α^{4/3} + ρ_β^{4/3}] dτ
//   where C_x_spin = 2^{1/3} * C_x = 2^{1/3} * (3/4)(3/π)^{1/3}
//
//   Energy density (per volume): f_x = -C_x_spin * [ρ_α^{4/3} + ρ_β^{4/3}]
//
//   v_x^α = ∂f_x/∂ρ_α = -(4/3) C_x_spin ρ_α^{1/3}
//   v_x^β = ∂f_x/∂ρ_β = -(4/3) C_x_spin ρ_β^{1/3}

void slater_exchange(double rho_a, double rho_b, double& fx, double& vx_a, double& vx_b)
{
    double Cx_spin = std::pow(2.0, 1.0 / 3.0) * kCx;

    double ra43 = std::pow(rho_a, 4.0 / 3.0);
    double rb43 = std::pow(rho_b, 4.0 / 3.0);

    // f_x = -Cx_spin * (ρ_α^{4/3} + ρ_β^{4/3})  (energy per volume)
    fx = -Cx_spin * (ra43 + rb43);

    vx_a = -(4.0 / 3.0) * Cx_spin * std::pow(rho_a, 1.0 / 3.0);
    vx_b = -(4.0 / 3.0) * Cx_spin * std::pow(rho_b, 1.0 / 3.0);
}

// ── PW92 correlation (LSDA base for PBE) ────────────────────────────────
//
// Perdew & Wang, Phys. Rev. B 45, 13244 (1992). The LDA correlation base of PBE
// (Perdew-Burke-Ernzerhof, PRL 77, 3865 (1996)). VWN5 is NOT correct for PBE --
// VWN5 and PW92 disagree by ~1e-4 Ha at typical densities, which propagates
// into a uniform PBE bias if mixed.
//
// PW92 form (same spin interpolation as VWN5 but with G(r_s) from the
// PW92 paper Table I, replacing VWN5's Pade ansatz):
//   ε_c(r_s, ζ) = ε_c^P(r_s)
//               + α_c(r_s) f(ζ)/f''(0) (1 - ζ^4)
//               + [ε_c^F(r_s) - ε_c^P(r_s)] f(ζ) ζ^4
//
//   G(r_s; A, α1, β1, β2, β3, β4, p) =
//       -2A(1 + α1 r_s) ln{1 + 1/[2A(β1 √r_s + β2 r_s + β3 r_s^{3/2} + β4 r_s^{p+1})]}

using electronic::internal::kPW92_A;
using electronic::internal::kPW92_F;
using electronic::internal::kPW92_P;
using electronic::internal::PW92Params;

// Returns G(r_s) and dG/dr_s for PW92 parameter set p.
template <bool Original = false, typename T>
void pw92_G(T rs, const PW92Params& p, T& G, T& dG_drs, bool rounded_pw92 = false)
{
    using std::log1p;
    using std::sqrt;
    const double A = (Original || rounded_pw92) ? p.A_original : p.A_mod;
    T sqrt_rs = sqrt(rs);
    T rs_3_2 = rs * sqrt_rs;
    const T rs2 = rs * rs; // Every published PW92 channel has p=1.

    // q1 = 2A(β1 √rs + β2 rs + β3 rs^{3/2} + β4 rs^{p+1})
    T q1 = 2.0 * A * (p.beta1 * sqrt_rs + p.beta2 * rs + p.beta3 * rs_3_2 + p.beta4 * rs2);
    T dq1_drs = 2.0 * A * (0.5 * p.beta1 / sqrt_rs + p.beta2 + 1.5 * p.beta3 * sqrt_rs + 2.0 * p.beta4 * rs);

    // q2 = ln(1 + 1/q1)
    T q2 = log1p(1.0 / q1);
    // dq2/drs = -1/q1² * dq1/drs / (1 + 1/q1) = -dq1/drs / (q1 * (q1 + 1))
    T dq2_drs = -dq1_drs / (q1 * (q1 + 1.0));

    // G = -2A(1 + α1 rs) q2
    T prefactor = 1.0 + p.alpha1 * rs;
    G = -2.0 * A * prefactor * q2;
    dG_drs = -2.0 * A * (p.alpha1 * q2 + prefactor * dq2_drs);
}

// The spin decomposition also needs the individual channels before mixing.
struct PW92Channels
{
    double unpolarized, polarized, stiffness;
};

// PW92 epsilon_c(rs,zeta) and its parameter derivatives [Hartree].
// This is an internal formula, not a density-functional output convention.
template <bool Original = false>
PW92Channels pw92_epsilon(double rs, const SpinPowers& spin, double& epsilon, double& dec_drs, double& dec_dz,
                          bool rounded_pw92 = false)
{
    // Three published roundings: the original A values with full-precision
    // curvature, the original table throughout, and the higher-precision
    // parameters used by PBE.
    constexpr double curvature = Original ? 1.709921 : kFppZero;
    const double zeta = spin.zeta;
    double ecP = 0;
    double ecF = 0;
    double ac = 0;
    double decP_drs = 0;
    double decF_drs = 0;
    double dac_drs = 0;
    pw92_G<Original>(rs, kPW92_P, ecP, decP_drs, rounded_pw92);
    double fz = 0;
    double dfz = 0;
    spin.interpolation(fz, dfz);
    // Zero spin-interpolation weights remove both polarized channels and
    // their first variations exactly; do not evaluate inactive logarithms.
    if (fz == 0 && dfz == 0)
    {
        epsilon = ecP;
        dec_drs = decP_drs;
        dec_dz = 0;
        return {ecP, 0, 0};
    }
    pw92_G<Original>(rs, kPW92_F, ecF, decF_drs, rounded_pw92);
    pw92_G<Original>(rs, kPW92_A, ac, dac_drs, rounded_pw92);
    // The stiffness row's G function gives -α_c; negate to get α_c.
    ac = -ac;
    dac_drs = -dac_drs;

    double z4 = zeta * zeta * zeta * zeta;

    // ε_c
    epsilon = ecP + ac * fz / curvature * (1.0 - z4) + (ecF - ecP) * fz * z4;

    // dε_c/drs
    dec_drs = decP_drs + dac_drs * fz / curvature * (1.0 - z4) + (decF_drs - decP_drs) * fz * z4;

    // dε_c/dζ
    double dz4 = 4.0 * zeta * zeta * zeta;
    dec_dz = ac / curvature * (dfz * (1.0 - z4) - fz * dz4) + (ecF - ecP) * (dfz * z4 + fz * dz4);
    return {ecP, ecF, ac};
}

// Complete PW92 functional: f_c [Hartree/Bohr^3] and df_c/drho_sigma.
template <bool Original, bool Clip = false>
void pw92_correlation(double rho_a, double rho_b, double& fc, double& vc_a, double& vc_b)
{
    const double physical_rho = rho_a + rho_b;
    rho_a = std::max(rho_a, kSpinDensMin);
    rho_b = std::max(rho_b, kSpinDensMin);
    double rho = rho_a + rho_b;
    double rs = std::pow(3.0 / (4.0 * units::pi * rho), 1.0 / 3.0);
    double zeta = (rho_a - rho_b) / rho;
    double epsilon = 0;
    double dec_drs = 0;
    double dec_dz = 0;
    // Computing 1 - |zeta| by subtraction loses significant digits in
    // the minority cube root. Form both fractions from the same floored
    // densities for molecular LDA_C_PW.
    auto spin = Original ? SpinPowers(zeta, 2 * rho_a / rho, 2 * rho_b / rho) : SpinPowers(zeta);
    if constexpr (Clip)
    {
        // A clipped fraction is frozen. Its epsilon^(4/3) contribution vanishes
        // on addition to the majority term in double precision.
        constexpr double limit = std::numeric_limits<double>::epsilon();
        if (spin.za <= limit)
            spin.a13 = 0;
        if (spin.zb <= limit)
            spin.b13 = 0;
    }
    pw92_epsilon<Original>(rs, spin, epsilon, dec_drs, dec_dz);
    double rs3_dec = (rs / 3.0) * dec_drs;
    vc_a = epsilon - rs3_dec - (zeta - 1.0) * dec_dz;
    vc_b = epsilon - rs3_dec - (zeta + 1.0) * dec_dz;
    fc = physical_rho * epsilon;
}

// M06-2X per spin. Keep the PW92 like-spin density and potential for
// subtraction from the total before applying the opposite-spin factor.
struct M06Spin
{
    double n, x, z, tau, dtau, local, potential;
    double energy, vrho, vsigma, vtau;
    bool below_bound;
};

template <bool First>
M06Spin m06_spin(double n, double sigma, double kinetic_density)
{
    using namespace internal::m062x;
    const double tau_w = sigma / (8 * n);
    const bool below_bound = kinetic_density < tau_w;
    const double tau = below_bound ? tau_w : kinetic_density;
    const double root = std::cbrt(n);
    const double n53 = n * root * root;
    const double inv53 = 1 / n53;
    const double x = sigma * inv53 / n;
    const double uniform = 0.3 * std::pow(6 * units::pi * units::pi, 2.0 / 3);
    const double z = 2 * (tau * inv53 - uniform);
    // At the spin floor neither exchange nor the polarized PW92 channel
    // contributes. Keep the reduced variables for opposite-spin correlation,
    // but subtract no local energy or potential for the screened spin.
    if (n <= kSpinDensMin)
        return {n, x, z, tau, 2 * inv53, 0, 0, 0, 0, 0, 0, below_bound};

    const double tau0 = uniform * n53;
    const double w = (tau0 - tau) / (tau0 + tau);
    const auto fit = polynomial<First>(exchange, w);
    electronic::internal::SpinExchange ex{};
    if (n < electronic::internal::kSpinExchangeDensityFloor)
    {
        ex = electronic::internal::pbe722_exchange(n, sigma);
    }
    else
    {
        electronic::internal::gga_exchange_spin(n, root, sigma, ex.energy, ex.potential, ex.sigma,
                                                electronic::kPbeParameters);
    }

    const double rs = std::cbrt(3 / (4 * units::pi)) / root;
    double ec = 0;
    double radial = 0;
    pw92_G(rs, kPW92_F, ec, radial);
    const auto h = correlation<First>(like, x, z, 2 * tau * inv53);
    // The Fermi-hole curvature factor D = 1 - tau_W/tau removes
    // the same-spin correlation of a single occupied orbital.
    const double ratio = tau_w / tau;
    const double d = (tau - tau_w) / tau;
    const double local = n * ec;
    M06Spin s{n, x, z, tau,        2 * inv53, local, ec - rs * radial / 3, ex.energy * fit.value + local * h.value * d,
              0, 0, 0, below_bound};
    if constexpr (First)
    {
        // In dilute tails w approaches -1. Differentiate the quotient
        // directly to avoid cancellation in both 1+w and 1-w².
        const double exchange_tau = -2 * ex.energy * fit.slope * (tau0 / (tau0 + tau)) / (tau0 + tau);
        const double dh = -(8 * x * h.dx + 10 * tau * inv53 * h.dz) / (3 * n);
        s.vrho = ex.potential * fit.value - (5.0 / 3) * (tau / n) * exchange_tau + s.potential * h.value * d +
                 local * (dh * d + h.value * ratio / n);
        s.vsigma = ex.sigma * fit.value + ec * (d * inv53 * h.dx - h.value / (8 * tau));
        s.vtau = exchange_tau + local * (d * s.dtau * h.dz + h.value * ratio / tau);
    }
    return s;
}

// Near full polarization the opposite-spin energy is O(q), where q is
// the minority fraction. Direct subtraction loses O(epsilon/q) relative
// accuracy, which carries into the minority sigma and tau derivatives.
double m06_opposite(const M06Spin& a, const M06Spin& b, double& va, double& vb)
{
    const double na = a.n;
    const double nb = b.n;
    const double n = na + nb;
    const double rs = std::cbrt(3 / (4 * units::pi * n));
    SpinPowers spin((na - nb) / n, 2 * na / n, 2 * nb / n);
    // Test 2 n_min <= epsilon (n_max + n_min) without rounding the
    // total across the boundary. The clipped spin power is constant.
    // Drop its polarized subtraction only, retaining the same-spin fit.
    constexpr double half_eps = std::numeric_limits<double>::epsilon() / 2;
    const auto& majority = na < nb ? b : a;
    const auto& minority = na < nb ? a : b;
    const bool clipped = minority.n - half_eps * majority.n <= half_eps * minority.n;
    if (clipped)
        (na < nb ? spin.a13 : spin.b13) = 0;
    double ec = 0;
    double dec_drs = 0;
    double polar = 0;
    const auto pw = pw92_epsilon(rs, spin, ec, dec_drs, polar);
    const double v = ec - rs * dec_drs / 3;
    va = v + spin.zb * polar - (clipped && na < nb ? 0 : a.potential);
    vb = v - spin.za * polar - (clipped && nb < na ? 0 : b.potential);

    const double q = minority.n / n;
    if (q >= 0.01)
        return n * ec - (majority.local + minority.local);

    // Split off F = G_polarized(rs) before mixing.
    const double log_majority = std::log1p(-q);
    const double df = spin_interpolation_difference(q, log_majority);
    const double dz4 = -4 * q * (1 - q) * (1 + spin.zeta * spin.zeta);
    const double gap = pw.polarized - pw.unpolarized;
    double mixing = df * gap + (1 + df) * dz4 * (gap - pw.stiffness / kFppZero);
    double d = std::expm1(-log_majority / 6);
    if (clipped)
    {
        // The endpoint subtracts separately normalized PW92 expressions.
        // Keep their O(epsilon) constant differences before multiplying by
        // n: they are as large as q here. With fl = binary64 rounding,
        // D = fl(2^(4/3)-2), N = fl(1/(2^(4/3)-2)), K = fl(1/f''(0)):
        constexpr double delta_f = -3.4832620127913427e-16; // N (2^fl(4/3) - 2 - D)
        constexpr double delta_a = 2.3220969484996066e-17;  // D (N K - 9/8)
        constexpr double delta_r = 2.0556314822397871e-17;  // fl(cbrt(2))/cbrt(2) - 1
        mixing += delta_f * gap + delta_a * pw.stiffness;
        d += delta_r / 2; // d is the relative change in sqrt(rs).
    }

    // For the majority radius R = rs/(1-q)^(1/3), form F(rs)-F(R)
    // from the change in the PW92 denominator Q and the log of a ratio.
    // Each power of sqrt(rs) changes by a factor (1+d)^k - 1.
    const double d2 = d * (2 + d);
    const double root = std::sqrt(rs);
    constexpr auto p = kPW92_F;
    constexpr double scale = 2 * p.A_mod;
    const double x = p.beta1 * root;
    const double y = p.beta2 * rs;
    const double z = p.beta3 * rs * root;
    const double w = p.beta4 * rs * rs;
    const double denominator = scale * (x + y + z + w);
    const double change = scale * (x * d + y * d2 + z * (d + d2 + d * d2) + w * d2 * (2 + d2));
    const double log_ratio = std::log1p(-change / ((denominator + change) * (1 + denominator)));
    const double prefactor = 1 + p.alpha1 * rs;
    const double shift = p.alpha1 * rs * d2;
    const double radial = scale * (prefactor + shift) * log_ratio - shift * pw.polarized / prefactor;
    return n * mixing + majority.n * radial + (minority.n * pw.polarized - (clipped ? 0 : minority.local));
}

// The total density screen applies before the individual spin floors.
template <bool Restricted, bool First>
void m06_batch(const electronic::XcBatch& in, electronic::XcOutput& out)
{
    constexpr double tau_min = 1e-20;
    constexpr double sigma_min = 1e-40;
    for (std::size_t i = 0; i < in.rho_alpha.size(); ++i)
    {
        const double total = in.rho_alpha[i] + in.rho_beta[i];
        if (total < kSpinDensMin)
        {
            out.energy_density[i] = 0;
            if constexpr (First)
            {
                out.vrho_alpha[i] = out.vrho_beta[i] = out.vtau_alpha[i] = out.vtau_beta[i] = 0;
                out.vsigma_aa[i] = out.vsigma_ab[i] = out.vsigma_bb[i] = 0;
            }
            continue;
        }

        const double na = Restricted ? total / 2 : std::max(kSpinDensMin, in.rho_alpha[i]);
        const double nb = Restricted ? na : std::max(kSpinDensMin, in.rho_beta[i]);
        const double ta =
            Restricted ? std::max(tau_min, in.tau_alpha[i] + in.tau_beta[i]) / 2 : std::max(tau_min, in.tau_alpha[i]);
        const double tb = Restricted ? ta : std::max(tau_min, in.tau_beta[i]);
        // Apply the curvature bound after flooring the physical ingredients.
        const double aa = Restricted ? std::max(sigma_min, in.sigma_aa[i] + 2 * in.sigma_ab[i] + in.sigma_bb[i]) / 4
                                     : std::max(sigma_min, in.sigma_aa[i]);
        const double bb = Restricted ? aa : std::max(sigma_min, in.sigma_bb[i]);
        auto a = m06_spin<First>(na, aa, ta);
        auto b = Restricted ? a : m06_spin<First>(nb, bb, tb);
        double va = 0;
        double vb = 0;
        const double opposite = m06_opposite(a, b, va, vb);
        const auto h = internal::m062x::correlation<First>(internal::m062x::unlike, a.x + b.x, a.z + b.z);
        out.energy_density[i] = (a.energy + b.energy + opposite * h.value) * (total / (na + nb));
        if constexpr (First)
        {
            const auto add_opposite = [&](M06Spin& s, double potential) {
                s.vrho += potential * h.value - opposite * (8 * s.x * h.dx + 5 * s.tau * s.dtau * h.dz) / (3 * s.n);
                s.vsigma += opposite * h.dx * s.dtau / (2 * s.n);
                s.vtau += opposite * h.dz * s.dtau;
                // Below the von Weizsäcker bound tau_W replaces tau.
                // Pull its variation back to rho and sigma in both fits.
                if (s.below_bound)
                {
                    s.vrho -= s.vtau * s.tau / s.n;
                    s.vsigma += s.vtau / (8 * s.n);
                    s.vtau = 0;
                }
            };
            add_opposite(a, va);
            if constexpr (!Restricted)
                add_opposite(b, vb);
            out.vrho_alpha[i] = a.vrho;
            out.vrho_beta[i] = Restricted ? a.vrho : b.vrho;
            out.vtau_alpha[i] = a.vtau;
            out.vtau_beta[i] = Restricted ? a.vtau : b.vtau;
            // Restricted sigma = aa + 2 ab + bb, with each spin at sigma/4.
            out.vsigma_aa[i] = Restricted ? a.vsigma / 2 : a.vsigma;
            out.vsigma_ab[i] = Restricted ? a.vsigma : 0;
            out.vsigma_bb[i] = Restricted ? a.vsigma / 2 : b.vsigma;
        }
    }
}

// ── VWN5 correlation ────────────────────────────────────────────────────

// ε_c(r_s, ζ) = ε_c^P(r_s) + α_c(r_s) f(ζ)/f''(0) (1 - ζ⁴)
//             + [ε_c^F(r_s) - ε_c^P(r_s)] f(ζ) ζ⁴
//
// where r_s = (3/(4πρ))^{1/3}, ζ = (ρ_α - ρ_β)/ρ

using electronic::internal::VwnSpin;

} // namespace

// ── VWN-RPA correlation ─────────────────────────────────────────────────

/// @brief RPA-parametrized VWN LDA correlation, spin-polarized.
///
/// Reuses the VWN5 Padé channel with the RPA
/// parameter columns and a two-channel spin blend
/// eps_c = F_P(1 - f(zeta)) + F_F f(zeta); unlike VWN5 the RPA energy
/// uses no spin-stiffness channel.
///
/// @param rho_a Alpha spin density [electrons/Bohr^3].
/// @param rho_b Beta spin density [electrons/Bohr^3].
/// @param[out] fc   Correlation energy density [Hartree/Bohr^3].
/// @param[out] vc_a dfc/drho_alpha, alpha potential [Hartree].
/// @param[out] vc_b dfc/drho_beta, beta potential [Hartree].
void vwn_rpa_correlation(double rho_a, double rho_b, double& fc, double& vc_a, double& vc_b)
{
    const double physical_rho = rho_a + rho_b;
    // Per-spin density floor.
    rho_a = std::max(rho_a, kSpinDensMin);
    rho_b = std::max(rho_b, kSpinDensMin);

    double rho = rho_a + rho_b;
    double x = std::sqrt(std::pow(3.0 / (4.0 * units::pi * rho), 1.0 / 3.0));
    double zeta = (rho_a - rho_b) / rho;

    // RPA paramagnetic / ferromagnetic Pade channels.
    double F_P = kVWN_RPA_P.energy(x);
    double F_F = kVWN_RPA_F.energy(x);
    double fz = 0;
    double dfz = 0;
    SpinPowers(zeta).interpolation(fz, dfz);
    const double epsilon = F_P * (1.0 - fz) + F_F * fz; // eps_c = F_P(1-f) + F_F f

    // d eps_c / dx, then (rs/3) d eps_c/drs = (x/6) d eps_c/dx.
    double dec_dx = kVWN_RPA_P.radial(x) * (1.0 - fz) + kVWN_RPA_F.radial(x) * fz;
    double rs3_dec = x / 6.0 * dec_dx;

    // d eps_c / d zeta = (F_F - F_P) f'(zeta).
    double dec_dz = (F_F - F_P) * dfz;

    vc_a = epsilon - rs3_dec - (zeta - 1.0) * dec_dz;
    vc_b = epsilon - rs3_dec - (zeta + 1.0) * dec_dz;
    fc = physical_rho * epsilon;
}

// ── PBE exchange ────────────────────────────────────────────────────────

// PBE exchange enhancement factor:
//   F_x(s) = 1 + κ - κ / (1 + μ s² / κ)
//   s = |∇ρ_σ| / (2 (6π²)^{1/3} ρ_σ^{4/3})
//   κ = 0.804,  μ = 0.21951
//
// The total exchange per spin channel:
//   E_x^PBE = E_x^LSDA * (1 + enhancement from F_x)
//
// Implementation: compute per-spin exchange with enhancement.

using ATV::electronic::internal::gga_exchange_spin;

// ── PBE correlation ─────────────────────────────────────────────────────

// PBE correlation gradient correction:
//   H(r_s, ζ, t) = γ φ³ ln{1 + (β/γ) t² [(1 + At²)/(1 + At² + A²t⁴)]}
//   A = (β/γ) / [exp(-ε_c^unif/(γφ³)) - 1]
//   t = |∇ρ| / (2 φ k_s ρ)
//   φ(ζ) = [(1+ζ)^{2/3} + (1-ζ)^{2/3}] / 2
//   k_s = √(4k_F/π),  k_F = (3π²ρ)^{1/3}
//   β = 0.066725,  γ = (1 - ln2)/π² ≈ 0.031091

namespace
{

constexpr double kPBE_gamma = 0.031090690869654895034; // (1 - ln2)/π²

void pbe_correlation(const DensityPowers& density, double sigma_aa, double sigma_ab, double sigma_bb, double& fc_pbe,
                     double& vc_a, double& vc_b, double& vsigma_aa, double& vsigma_ab, double& vsigma_bb,
                     double beta = ATV::electronic::kPbeParameters.beta, bool rounded_pw92 = false)
{
    // The LDA formula uses the same spin floor as standalone PW92; its
    // epsilon stays local until the final physical-density multiplication.
    const double rho_a = density.alpha;
    const double rho_b = density.beta;
    const double lda_a = std::max(rho_a, kSpinDensMin);
    const double lda_b = std::max(rho_b, kSpinDensMin);
    const double lda_rho = lda_a + lda_b;
    const double lda_rs = std::cbrt(3.0 / (4.0 * units::pi * lda_rho));
    const double lda_zeta = (lda_a - lda_b) / lda_rho;
    const SpinPowers lda_spin(lda_zeta);
    double ec_lda = 0;
    double dec_drs = 0;
    double dec_dz = 0;
    pw92_epsilon(lda_rs, lda_spin, ec_lda, dec_drs, dec_dz, rounded_pw92);
    const double rs3_dec = (lda_rs / 3.0) * dec_drs;
    const double vc_lda_a = ec_lda - rs3_dec - (lda_zeta - 1.0) * dec_dz;
    const double vc_lda_b = ec_lda - rs3_dec - (lda_zeta + 1.0) * dec_dz;

    double rho = rho_a + rho_b;
    double zeta = (rho_a - rho_b) / rho;
    zeta = std::max(-1.0 + 1e-14, std::min(1.0 - 1e-14, zeta));

    const SpinPowers spin = zeta == lda_spin.zeta ? lda_spin : SpinPowers(zeta);
    const double za = spin.za;
    const double zb = spin.zb;
    const double za13 = spin.a13;
    const double zb13 = spin.b13;
    const double za23 = za13 * za13;
    const double zb23 = zb13 * zb13;
    const double phi = 0.5 * (za23 + zb23);
    double phi3 = phi * phi * phi;

    // k_F and k_s
    const double kF = std::cbrt(3.0 * units::pi * units::pi * rho);
    double ks = std::sqrt(4.0 * kF / units::pi);

    // t = |∇ρ| / (2 φ k_s ρ)
    double sigma_total = sigma_aa + 2.0 * sigma_ab + sigma_bb;
    double grad_rho = std::sqrt(std::max(sigma_total, 0.0));
    double t = grad_rho / (2.0 * phi * ks * rho);
    double t2 = t * t;

    // A coefficient
    double exp_arg = -ec_lda / (kPBE_gamma * phi3);
    const double exp_minus_one = std::expm1(exp_arg);
    const double exp_val = 1.0 + exp_minus_one;
    const double A = (beta / kPBE_gamma) / exp_minus_one;

    // H(r_s, ζ, t)
    const double u = A * t2;
    const double q = 1.0 / (1.0 + u + u * u);
    const double ratio = (beta / kPBE_gamma) * t2 * (1.0 + u) * q;
    const double log_ratio = std::log1p(ratio);
    const double H = kPBE_gamma * phi3 * log_ratio;

    fc_pbe = rho * (ec_lda + H);

    // As in restricted_pbe_batches, differentiate t²(1+u)q before
    // evaluation. The quotient rule otherwise cancels at large u.
    const double scale = beta * phi3 * q * q / (1.0 + ratio);
    const double dH_dt2 = scale * (1.0 + 2.0 * u);

    // dt²/dσ_total: t² = σ_total / (4 φ² k_s² ρ²)
    double dt2_dsigma = 1.0 / (4.0 * phi * phi * ks * ks * rho * rho);

    // dt²/dρ = -(7/3) t²/ρ  (t ~ ρ^{-7/6}, t² ~ ρ^{-7/3})
    // t² = σ/(4φ²ks²ρ²), ks² = 4kF/π, kF ~ ρ^{1/3}
    // t² ~ σ / (φ² ρ^{1/3} ρ²) = σ / (φ² ρ^{7/3})
    // dt²/dρ = -(7/3) t²/ρ  (at fixed σ and ζ)

    // For v_sigma: H depends on σ_total only through t²
    double dH_dsigma_total = dH_dt2 * dt2_dsigma;

    // σ_total = σ_αα + 2σ_αβ + σ_ββ
    vsigma_aa = rho * dH_dsigma_total;
    vsigma_ab = 2.0 * rho * dH_dsigma_total;
    vsigma_bb = rho * dH_dsigma_total;

    // With f_c = ρ (ec_lda + H), the potential is
    //   dfc/dρ_σ = vc_lda_σ + H + ρ dH/dρ_σ   (at fixed σ's).
    //
    // dH/dρ_σ uses dphi/dρ_σ directly, because dphi/dzeta diverges at full polarization
    // (zeta = +/-1):
    //   phi = [(1+zeta)^{2/3} + (1-zeta)^{2/3}]/2,
    //   za = 1+zeta = 2*rho_a/rho,  zb = 1-zeta = 2*rho_b/rho.
    // When za or zb < zeta_threshold, that term's derivative is clamped to 0.

    static constexpr double kZetaThreshold = 2.2204460492503131e-16; // DBL_EPSILON

    // dphi/drho_sigma: direct computation avoiding dphi/dzeta singularity.
    // dzeta/drho_a = (1-zeta)/rho = zb/rho
    // dzeta/drho_b = -(1+zeta)/rho = -za/rho
    //
    // dphi/drho_sigma is the sum of the derivatives of the two terms:
    //   d/drho_a [(1+zeta)^{2/3}] / 2 = (2/3)(1+zeta)^{-1/3} * (dzeta/drho_a) / 2
    //                                   = (1/3)*za^{-1/3} * zb/rho  [if za > threshold]
    //   d/drho_a [(1-zeta)^{2/3}] / 2 = (2/3)(1-zeta)^{-1/3} * (-dzeta/drho_a) / 2
    //                                   = -(1/3)*zb^{-1/3} * zb/rho = -(1/3)*zb^{2/3}/rho  [if zb > threshold]
    //
    // Note: the zb^{-1/3} * zb = zb^{2/3} form is safe even as zb -> 0, but the
    // threshold is still applied.

    double dphi_drho_a = 0;
    double dphi_drho_b = 0;
    {
        double term_a_da = (za > kZetaThreshold) ? (1.0 / 3.0) * (1.0 / za13) * zb / rho : 0.0;
        double term_b_da = (zb > kZetaThreshold) ? -(1.0 / 3.0) * zb23 / rho : 0.0;
        dphi_drho_a = term_a_da + term_b_da;

        double term_a_db = (za > kZetaThreshold) ? -(1.0 / 3.0) * za23 / rho : 0.0;
        double term_b_db = (zb > kZetaThreshold) ? (1.0 / 3.0) * (1.0 / zb13) * za / rho : 0.0;
        dphi_drho_b = term_a_db + term_b_db;
    }

    // dt^2/drho_a, dt^2/drho_b: t^2 = sigma/(4*phi^2*ks^2*rho^2)
    // t^2 depends on rho_sigma through rho, ks (via kF ~ rho^{1/3}), and phi (via zeta).
    // At fixed sigma and zeta: dt^2/drho = -(7/3)*t^2/rho
    // Zeta dependence:         dt^2/dphi = -2*t^2/phi (since t^2 ~ 1/phi^2)
    double dt2_drho = -(7.0 / 3.0) * t2 / rho;
    double dt2_dphi = -2.0 * t2 / phi;

    // dA/drho_sigma: A depends on ec_lda (through vc_lda) and phi.
    // A = (beta/gamma) / (exp(-ec_lda/(gamma*phi^3)) - 1)
    double dA_dfactor = A * A * exp_val / (beta / kPBE_gamma);
    double dA_dec_lda = dA_dfactor / (kPBE_gamma * phi3);
    double dA_dphi = dA_dfactor * (-3.0 * ec_lda / (kPBE_gamma * phi3 * phi));

    // dec_lda/drho_a = (vc_lda_a - ec_lda) / rho
    // (from: d(rho*ec)/drho_a = ec + rho*dec/drho_a = vc_lda_a)
    double dec_lda_drho_a = (vc_lda_a - ec_lda) / rho;
    double dec_lda_drho_b = (vc_lda_b - ec_lda) / rho;

    // dH/dA: from the ratio expression
    const double dH_dA = -scale * t2 * t2 * u * (2.0 + u);

    // dH/dphi: H = gamma * phi^3 * ln(1+ratio)
    // Explicit phi^3 prefactor:
    double dH_dphi_explicit = 3.0 * kPBE_gamma * phi * phi * log_ratio;
    // Implicit phi dependence through t^2 (t^2 ~ 1/phi^2):
    double dH_dphi_implicit = dH_dt2 * dt2_dphi;
    // Implicit phi dependence through A:
    double dH_dphi_A = dH_dA * dA_dphi;
    double dH_dphi_total = dH_dphi_explicit + dH_dphi_implicit + dH_dphi_A;

    // Assemble dH/drho_sigma:
    // H depends on rho_sigma through: rho (-> kF, ks, t), zeta (-> phi), ec_lda (-> A).
    // Use dt2_drho (constant-phi part) to avoid double-counting the phi path,
    // which is fully handled by dH_dphi_total * dphi_drho_sigma.
    double dH_drho_a = dH_dt2 * dt2_drho + dH_dA * (dA_dec_lda * dec_lda_drho_a) + dH_dphi_total * dphi_drho_a;

    double dH_drho_b = dH_dt2 * dt2_drho + dH_dA * (dA_dec_lda * dec_lda_drho_b) + dH_dphi_total * dphi_drho_b;

    // Final: v_c^sigma = d(rho*(ec_lda + H))/drho_sigma = vc_lda_sigma + H + rho * dH/drho_sigma
    vc_a = vc_lda_a + H + rho * dH_drho_a;
    vc_b = vc_lda_b + H + rho * dH_drho_b;
}

} // namespace

// Closed-shell specialization of gga_exchange_spin and pbe_correlation.
// With zeta=0, phi=1 and dphi/dzeta=0. Work in total density and
// sigma=|grad rho|^2, sharing one cube root between rs, kF and exchange.
int restricted_pbe_batches(int n, const double* rho, const double* const grad[3], double* energy, double* potential,
                           double* const flux[3], bool rounded_pw92)
{
    using B = xsimd::batch<double>;
    constexpr int width = B::size;
    constexpr auto p = electronic::kPbeParameters;
    constexpr double gamma = kPBE_gamma;
    constexpr double b = p.beta / gamma;
    const double kf_scale = std::cbrt(3.0 * units::pi * units::pi);
    const double rs_scale = std::cbrt(3.0 / (4.0 * units::pi));
    int i = 0;
    for (; i <= n - width; i += width)
    {
        const B raw = B::load_unaligned(rho + i);
        const auto active = raw >= B(kRhoMin);
        const B r = xsimd::select(active, raw, B(1.0));
        const B root = xsimd::cbrt(r);
        const B kf = kf_scale * root;
        const B gx = B::load_unaligned(grad[0] + i);
        const B gy = B::load_unaligned(grad[1] + i);
        const B gz = B::load_unaligned(grad[2] + i);
        const B sigma = gx * gx + gy * gy + gz * gz;

        const B ds = 0.25 / (kf * kf * r * r);
        const B s2 = sigma * ds;
        const B inv = 1.0 / (1.0 + (p.mu / p.kappa) * s2);
        const B fx = 1.0 + p.kappa - p.kappa * inv;
        const B dfx = p.mu * inv * inv;
        const B ex = -kCx * root;
        const B vx = ex * ((4.0 / 3.0) * fx - (8.0 / 3.0) * s2 * dfx);

        const B rs = rs_scale / root;
        B ec;
        B dec;
        pw92_G(rs, kPW92_P, ec, dec, rounded_pw92);
        const B scaled_dec = (-1.0 / 3.0) * rs * dec; // rho d(ec)/d(rho)
        const B dt = (units::pi / 16.0) / (kf * r * r);
        const B t2 = sigma * dt;
        const B e = xsimd::exp(-ec / gamma);
        const B a = b / (e - 1.0);
        const B u = a * t2;
        const B q = 1.0 / (1.0 + u + u * u);
        const B ratio = b * t2 * (1.0 + u) * q;
        const B h = gamma * xsimd::log(1.0 + ratio);
        // Differentiate t²(1+u)/(1+u+u²) with u=A t².
        const B scale = p.beta * q * q / (1.0 + ratio);
        const B dh_dt2 = scale * (1.0 + 2.0 * u);
        const B dh_da = -scale * t2 * t2 * u * (2.0 + u);
        const B da_dec = a * a * e / p.beta;
        const B vc = ec + h + scaled_dec * (1.0 + dh_da * da_dec) - (7.0 / 3.0) * t2 * dh_dt2;

        const B zero(0.0);
        xsimd::select(active, r * (ex * fx + ec + h), zero).store_unaligned(energy + i);
        xsimd::select(active, vx + vc, zero).store_unaligned(potential + i);
        const B factor = xsimd::select(active, 2.0 * r * (ex * dfx * ds + dh_dt2 * dt), zero);
        (factor * gx).store_unaligned(flux[0] + i);
        (factor * gy).store_unaligned(flux[1] + i);
        (factor * gz).store_unaligned(flux[2] + i);
    }
    return i;
}

// ── Hybrid metadata ─────────────────────────────────────────────────────

double hybrid_exchange_fraction(XCType type)
{
    switch (type)
    {
    case XCType::Custom:
    case XCType::LSDA:
    case XCType::PW92:
    case XCType::PZ81:
    case XCType::SlaterPW92:
    case XCType::PADE:
        return 0.0;
    case XCType::PBE:
        return 0.0;
    case XCType::PBEsol:
        return 0.0;
    case XCType::RevPBE:
        return 0.0; // pure GGA (κ-revised PBE exchange + PBE correlation)
    case XCType::PW86PBE:
    case XCType::RPBE:
        return 0.0; // pure GGA with PBE correlation
    case XCType::BLYP:
        return 0.0; // pure GGA (B88 + LYP); no exact exchange
    case XCType::OptB88VdW:
        return 0.0; // pure GGA (optB88 + PW92); no exact exchange
    case XCType::B3LYP:
        return 0.20; // B3LYP
    case XCType::PBE0:
        return 0.25; // PBE0
    case XCType::B2PLYP:
        return 0.53; // Grimme B2PLYP a_x (JCP 124, 034108 (2006))
    case XCType::M062X:
        return 1 - internal::m062x::exchange[0];
    case XCType::WB97X:
        return 1 - internal::wb97x::exchange[0];
    case XCType::WB97M:
        return 0.15; // Full Coulomb; the erf part adds 0.85 at long range.
    case XCType::CAMB3LYP:
        return 0.19; // Yanai α (short-range / bare-Coulomb HF weight)
    }
    return 0.0;
}

RshExchangeParams rsh_exchange_params(XCType type)
{
    RshExchangeParams p;
    p.alpha = hybrid_exchange_fraction(type);
    if (type == XCType::CAMB3LYP)
    {
        p.beta = 0.46; // Yanai β (erf-Coulomb HF weight)
        p.mu = 0.33;   // Yanai μ [1/Bohr]
    }
    else if (type == XCType::WB97M || type == XCType::WB97X)
    {
        p.beta = 1 - p.alpha;
        p.mu = 0.3;
    }
    return p;
}

double hybrid_pt2_fraction(XCType type)
{
    switch (type)
    {
    case XCType::B2PLYP:
        return 0.27; // Grimme B2PLYP a_c
    case XCType::Custom:
    case XCType::LSDA:
    case XCType::PW92:
    case XCType::PZ81:
    case XCType::SlaterPW92:
    case XCType::PADE:
    case XCType::PBE:
    case XCType::PBEsol:
    case XCType::RevPBE:
    case XCType::PW86PBE:
    case XCType::RPBE:
    case XCType::BLYP:
    case XCType::OptB88VdW:
    case XCType::B3LYP:
    case XCType::PBE0:
    case XCType::CAMB3LYP:
    case XCType::M062X:
    case XCType::WB97X:
    case XCType::WB97M:
        return 0.0;
    }
    return 0.0;
}

bool is_gga(XCType type)
{
    switch (type)
    {
    case XCType::Custom:
        throw std::invalid_argument("XC: custom ingredients belong to the provider");
    case XCType::LSDA:
    case XCType::PW92:
    case XCType::PZ81:
    case XCType::SlaterPW92:
    case XCType::PADE:
        return false;
    case XCType::PBE:
        return true;
    case XCType::PBEsol:
        return true;
    case XCType::RevPBE:
        return true;
    case XCType::PW86PBE:
    case XCType::RPBE:
        return true;
    case XCType::BLYP:
        return true;
    case XCType::OptB88VdW:
        return true; // optB88 GGA exchange (PW92 LDA correlation)
    case XCType::B3LYP:
        return true;
    case XCType::PBE0:
        return true;
    case XCType::B2PLYP:
        return true; // B88 + LYP semi-local GGA
    case XCType::CAMB3LYP:
    case XCType::M062X:
    case XCType::WB97X:
    case XCType::WB97M:
        return true;
    }
    return false;
}

// ── Semi-local hybrid component evaluators ──────────────────────────────
//
// B3LYP semi-local mix (absolute coefficients):
//   0.08*Slater-X + 0.72*B88-X + 0.19*VWN_RPA-C + 0.81*LYP-C
// The 0.20 exact-HF-exchange admixture is applied by the Fock builder, not
// here. The semi-local coefficients are absolute -- there is no
// (1-alpha_hf) rescaling.
//
// B88-X is the FULL Becke-88 GGA exchange (it includes its own LDA Slater
// base plus the gradient enhancement); the 0.08*Slater term is the extra
// pure-LDA exchange of the B3LYP recipe, not a double count.

namespace
{

constexpr double kB3LYP_cSlater = 0.08; ///< absolute Slater-X coefficient.
constexpr double kB3LYP_cB88 = 0.72;    ///< absolute B88-X coefficient.
constexpr double kB3LYP_cVWN = 0.19;    ///< absolute VWN_RPA-C coefficient.
constexpr double kB3LYP_cLYP = 0.81;    ///< absolute LYP-C coefficient.
constexpr double kPBE0_cX = 0.75;       ///< PBE0 semi-local PBE exchange scale.
// B2PLYP semi-local (Grimme 2006): (1-a_x)*B88 + (1-a_c)*LYP with a_x=0.53,
// a_c=0.27. Exact HF (a_x) and PT2 (a_c) are applied outside evaluate_xc.
constexpr double kB2PLYP_cB88 = 0.47; ///< (1 − 0.53) absolute B88-X scale.
constexpr double kB2PLYP_cLYP = 0.73; ///< (1 − 0.27) absolute LYP-C scale.

// Pure BLYP GGA (B88-X + LYP-C at unit weights). No HF-exchange admixture, no
// extra Slater / VWN-RPA mix — those enter only the B3LYP hybrid recipe below.
void blyp_pure(double ra, double rb, double sigma_aa, double sigma_ab, double sigma_bb, XCOutput& out)
{
    double sa = std::max(sigma_aa, 0.0);
    double sb = std::max(sigma_bb, 0.0);
    double s_ave = 0.5 * (sa + sb);
    double sab = std::min(std::max(sigma_ab, -s_ave), +s_ave);

    // Full B88 exchange (per-spin, per-volume energy + potentials).
    double exb_a = 0;
    double vrho_b_a = 0;
    double vsig_b_aa = 0;
    double exb_b = 0;
    double vrho_b_b = 0;
    double vsig_b_bb = 0;
    b88_exchange_spin(ra, sa, exb_a, vrho_b_a, vsig_b_aa);
    b88_exchange_spin(rb, sb, exb_b, vrho_b_b, vsig_b_bb);

    // Full LYP GGA correlation (per-volume f + potentials).
    double fc_lyp = 0;
    double vc_lyp_a = 0;
    double vc_lyp_b = 0;
    double vsig_l_aa = 0;
    double vsig_l_ab = 0;
    double vsig_l_bb = 0;
    lyp_correlation(ra, rb, sa, sab, sb, fc_lyp, vc_lyp_a, vc_lyp_b, vsig_l_aa, vsig_l_ab, vsig_l_bb);

    out.energy_density = exb_a + exb_b + fc_lyp;
    out.vrho_alpha = vrho_b_a + vc_lyp_a;
    out.vrho_beta = vrho_b_b + vc_lyp_b;
    out.vsigma_aa = vsig_b_aa + vsig_l_aa;
    out.vsigma_ab = vsig_l_ab;
    out.vsigma_bb = vsig_b_bb + vsig_l_bb;
}

// Evaluate the B3LYP semi-local energy density / potential at one grid point.
// All outputs follow the canonical per-volume energy convention;
// vrho_* and vsigma_* are derivatives of this same energy density.
void b3lyp_semilocal(double ra, double rb, double sigma_aa, double sigma_ab, double sigma_bb, XCOutput& out)
{
    // 0.08 * Slater exchange (per-volume f + potentials).
    double ex_s = 0;
    double vx_s_a = 0;
    double vx_s_b = 0;
    slater_exchange(ra, rb, ex_s, vx_s_a, vx_s_b);

    // 0.72 * B88 exchange (per-spin, per-volume energy + potentials).
    double sa = std::max(sigma_aa, 0.0);
    double sb = std::max(sigma_bb, 0.0);
    double exb_a = 0;
    double vrho_b_a = 0;
    double vsig_b_aa = 0;
    double exb_b = 0;
    double vrho_b_b = 0;
    double vsig_b_bb = 0;
    b88_exchange_spin(ra, sa, exb_a, vrho_b_a, vsig_b_aa);
    b88_exchange_spin(rb, sb, exb_b, vrho_b_b, vsig_b_bb);

    // 0.19 * VWN-RPA LDA correlation (per-volume f + potentials).
    double fc_vwn = 0;
    double vc_vwn_a = 0;
    double vc_vwn_b = 0;
    vwn_rpa_correlation(ra, rb, fc_vwn, vc_vwn_a, vc_vwn_b);

    // 0.81 * LYP GGA correlation (per-volume f + potentials).
    double s_ave = 0.5 * (sa + sb);
    double sab = std::min(std::max(sigma_ab, -s_ave), +s_ave);
    double fc_lyp = 0;
    double vc_lyp_a = 0;
    double vc_lyp_b = 0;
    double vsig_l_aa = 0;
    double vsig_l_ab = 0;
    double vsig_l_bb = 0;
    lyp_correlation(ra, rb, sa, sab, sb, fc_lyp, vc_lyp_a, vc_lyp_b, vsig_l_aa, vsig_l_ab, vsig_l_bb);

    out.energy_density =
        kB3LYP_cB88 * (exb_a + exb_b) + kB3LYP_cSlater * ex_s + kB3LYP_cVWN * fc_vwn + kB3LYP_cLYP * fc_lyp;
    out.vrho_alpha = kB3LYP_cSlater * vx_s_a + kB3LYP_cB88 * vrho_b_a + kB3LYP_cVWN * vc_vwn_a + kB3LYP_cLYP * vc_lyp_a;
    out.vrho_beta = kB3LYP_cSlater * vx_s_b + kB3LYP_cB88 * vrho_b_b + kB3LYP_cVWN * vc_vwn_b + kB3LYP_cLYP * vc_lyp_b;
    out.vsigma_aa = kB3LYP_cB88 * vsig_b_aa + kB3LYP_cLYP * vsig_l_aa;
    out.vsigma_ab = kB3LYP_cLYP * vsig_l_ab;
    out.vsigma_bb = kB3LYP_cB88 * vsig_b_bb + kB3LYP_cLYP * vsig_l_bb;
}

// Standard CAM-B3LYP (Yanai 2004): (1-alpha-beta)*B88 + beta*ITYH-B88(mu) +
// .19*VWN5 + .81*LYP. ITYH is short-range exchange. The Fock builder separately
// carries alpha*K[1/r] + beta*K[erf(mu*r)/r]. CAM uses VWN5, unlike B3LYP's
// VWN-RPA.
void cam_b3lyp_semilocal(double ra, double rb, double sigma_aa, double sigma_ab, double sigma_bb, XCOutput& out)
{
    const auto cam = rsh_exchange_params(XCType::CAMB3LYP);
    const double full = 1.0 - cam.alpha - cam.beta;
    const double sa = std::max(sigma_aa, 0.0);
    const double sb = std::max(sigma_bb, 0.0);
    const double s_ave = 0.5 * (sa + sb);
    const double sab = std::clamp(sigma_ab, -s_ave, s_ave);
    double ex_a = 0;
    double vx_a = 0;
    double vs_a = 0;
    double ex_b = 0;
    double vx_b = 0;
    double vs_b = 0;
    double sr_a = 0;
    double vr_a = 0;
    double vss_a = 0;
    double sr_b = 0;
    double vr_b = 0;
    double vss_b = 0;
    b88_exchange_spin(ra, sa, ex_a, vx_a, vs_a);
    b88_exchange_spin(rb, sb, ex_b, vx_b, vs_b);
    attenuate_b88_spin(ra, cam.mu, ex_a, vx_a, vs_a, sr_a, vr_a, vss_a);
    attenuate_b88_spin(rb, cam.mu, ex_b, vx_b, vs_b, sr_b, vr_b, vss_b);
    double vwn_a = 0;
    double vwn_b = 0;
    const double vwn = (ra + rb) * VwnSpin::correlation<false>(ra, rb, vwn_a, vwn_b);
    double lyp = 0;
    double lyp_a = 0;
    double lyp_b = 0;
    double lyp_aa = 0;
    double lyp_ab = 0;
    double lyp_bb = 0;
    lyp_correlation(ra, rb, sa, sab, sb, lyp, lyp_a, lyp_b, lyp_aa, lyp_ab, lyp_bb);
    const double exchange = full * (ex_a + ex_b) + cam.beta * (sr_a + sr_b);
    out.energy_density = b88_energy_density(ra, rb, exchange) + 0.19 * vwn + 0.81 * lyp;
    out.vrho_alpha = full * vx_a + cam.beta * vr_a + 0.19 * vwn_a + 0.81 * lyp_a;
    out.vrho_beta = full * vx_b + cam.beta * vr_b + 0.19 * vwn_b + 0.81 * lyp_b;
    out.vsigma_aa = full * vs_a + cam.beta * vss_a + 0.81 * lyp_aa;
    out.vsigma_ab = 0.81 * lyp_ab;
    out.vsigma_bb = full * vs_b + cam.beta * vss_b + 0.81 * lyp_bb;
}

// Evaluate the B2PLYP semi-local energy density / potential at one grid point.
// Semi-local only: 0.47*B88 + 0.73*LYP. HF a_x=0.53 is applied by the Fock
// builder; PT2 a_c=0.27 is applied by the MP2 path after SCF.
void b2plyp_semilocal(double ra, double rb, double sigma_aa, double sigma_ab, double sigma_bb, XCOutput& out)
{
    double sa = std::max(sigma_aa, 0.0);
    double sb = std::max(sigma_bb, 0.0);
    double s_ave = 0.5 * (sa + sb);
    double sab = std::min(std::max(sigma_ab, -s_ave), +s_ave);

    double exb_a = 0;
    double vrho_b_a = 0;
    double vsig_b_aa = 0;
    double exb_b = 0;
    double vrho_b_b = 0;
    double vsig_b_bb = 0;
    b88_exchange_spin(ra, sa, exb_a, vrho_b_a, vsig_b_aa);
    b88_exchange_spin(rb, sb, exb_b, vrho_b_b, vsig_b_bb);

    double fc_lyp = 0;
    double vc_lyp_a = 0;
    double vc_lyp_b = 0;
    double vsig_l_aa = 0;
    double vsig_l_ab = 0;
    double vsig_l_bb = 0;
    lyp_correlation(ra, rb, sa, sab, sb, fc_lyp, vc_lyp_a, vc_lyp_b, vsig_l_aa, vsig_l_ab, vsig_l_bb);

    out.energy_density = kB2PLYP_cB88 * (exb_a + exb_b) + kB2PLYP_cLYP * fc_lyp;
    out.vrho_alpha = kB2PLYP_cB88 * vrho_b_a + kB2PLYP_cLYP * vc_lyp_a;
    out.vrho_beta = kB2PLYP_cB88 * vrho_b_b + kB2PLYP_cLYP * vc_lyp_b;
    out.vsigma_aa = kB2PLYP_cB88 * vsig_b_aa + kB2PLYP_cLYP * vsig_l_aa;
    out.vsigma_ab = kB2PLYP_cLYP * vsig_l_ab;
    out.vsigma_bb = kB2PLYP_cB88 * vsig_b_bb + kB2PLYP_cLYP * vsig_l_bb;
}

// optB88 exchange with PW92 correlation in the original rounding. Klimeš,
// Bowler, Michaelides, J. Phys.: Condens. Matter 22, 022201 (2010) fit
// F(s) = 1 + μ s² / (1 + β s asinh(c s)), c = 2^(4/3) (3π²)^(1/3), with
// μ = 0.22 and μ/β = 1.2. In x = |∇ρ_σ| / ρ_σ^(4/3) = 2 (6π²)^(1/3) s, the
// variable of B88, this is μ (3/2) (3/4π)^(1/3) / (4 (6π²)^(2/3)) for its beta.
void optb88_vdw_semilocal(double ra, double rb, double sigma_aa, double sigma_bb, XCOutput& out)
{
    constexpr double beta = 0.00336865923905927;
    constexpr double gamma = 6.98131700797731;
    double exb_a = 0;
    double vrho_x_a = 0;
    double vsig_x_aa = 0;
    double exb_b = 0;
    double vrho_x_b = 0;
    double vsig_x_bb = 0;
    b88_exchange_spin(ra, std::max(sigma_aa, 0.0), exb_a, vrho_x_a, vsig_x_aa, beta, gamma);
    if (ra == rb && sigma_aa == sigma_bb)
    {
        exb_b = exb_a;
        vrho_x_b = vrho_x_a;
        vsig_x_bb = vsig_x_aa;
    }
    else
    {
        b88_exchange_spin(rb, std::max(sigma_bb, 0.0), exb_b, vrho_x_b, vsig_x_bb, beta, gamma);
    }

    double fc = 0;
    double vc_a = 0;
    double vc_b = 0;
    pw92_correlation</*Original=*/true>(ra, rb, fc, vc_a, vc_b);

    out.energy_density = exb_a + exb_b + fc;
    out.vrho_alpha = vrho_x_a + vc_a;
    out.vrho_beta = vrho_x_b + vc_b;
    out.vsigma_aa = vsig_x_aa;
    out.vsigma_ab = 0.0;
    out.vsigma_bb = vsig_x_bb;
}

// Evaluate the PBE0 semi-local energy density / potential at one grid point.
// PBE0 reuses the native PBE engine: the PBE exchange contribution is scaled
// by 0.75; PBE correlation stays at 1.0.
void pbe0_semilocal(double ra, double rb, double sigma_aa, double sigma_ab, double sigma_bb, XCOutput& out)
{
    double sa = std::max(sigma_aa, 0.0);
    double sb = std::max(sigma_bb, 0.0);
    double s_ave = 0.5 * (sa + sb);
    double sab = std::min(std::max(sigma_ab, -s_ave), +s_ave);

    const DensityPowers density(ra, rb);
    // PBE exchange (per-spin, per-volume).
    double ex_pbe_a = 0;
    double vrho_x_a = 0;
    double vsig_x_aa = 0;
    double ex_pbe_b = 0;
    double vrho_x_b = 0;
    double vsig_x_bb = 0;
    gga_exchange_spin(ra, density.alpha13, sa, ex_pbe_a, vrho_x_a, vsig_x_aa, ATV::electronic::kPbeParameters);
    gga_exchange_spin(rb, density.beta13, sb, ex_pbe_b, vrho_x_b, vsig_x_bb, ATV::electronic::kPbeParameters);

    // PBE correlation: PW92 LDA base + gradient correction.
    double fc_pbe = 0;
    double vc_pbe_a = 0;
    double vc_pbe_b = 0;
    double vsig_c_aa = 0;
    double vsig_c_ab = 0;
    double vsig_c_bb = 0;
    pbe_correlation(density, sa, sab, sb, fc_pbe, vc_pbe_a, vc_pbe_b, vsig_c_aa, vsig_c_ab, vsig_c_bb);

    // 0.75 * PBE-X + 1.00 * PBE-C.
    out.energy_density = kPBE0_cX * (ex_pbe_a + ex_pbe_b) + fc_pbe;
    out.vrho_alpha = kPBE0_cX * vrho_x_a + vc_pbe_a;
    out.vrho_beta = kPBE0_cX * vrho_x_b + vc_pbe_b;
    out.vsigma_aa = kPBE0_cX * vsig_x_aa + vsig_c_aa;
    out.vsigma_ab = vsig_c_ab;
    out.vsigma_bb = kPBE0_cX * vsig_x_bb + vsig_c_bb;
}

// Original ωB97X, DOI 10.1063/1.2834918. The spin terms depend on q_s,
// the opposite-spin polynomial on (q_a+q_b)/2. No mixed Gram term enters.
XCOutput wb97x_semilocal(double ra, double rb, double aa, double bb)
{
    using namespace internal::wb97x;
    const double total = ra + rb;
    if (total < kSpinDensMin)
        return {};
    const DensityPowers n(std::max(ra, kSpinDensMin), std::max(rb, kSpinDensMin));
    const double rho = n.alpha + n.beta;
    const double mu = rsh_exchange_params(XCType::WB97X).mu;
    const double radius = std::cbrt(3 / (4 * units::pi));
    struct Channel
    {
        double inverse, q, correlation = 0, potential = 0, energy = 0, vrho = 0, dq = 0;
    };
    const auto channel = [&](double density, double root, double sigma) {
        const double power = density * root;
        const double inverse = 1 / (power * power);
        static const double floor = std::pow(kSpinDensMin, 4.0 / 3.0);
        const double q = std::max(sigma, floor * floor) * inverse;
        Channel s{inverse, q};
        if (density <= kSpinDensMin)
            return s;
        const double rs = radius / root;
        double ec = 0;
        double radial = 0;
        pw92_G<true>(rs, kPW92_F, ec, radial);
        s.correlation = density * ec;
        s.potential = ec - rs * radial / 3;

        // ITYH on unenhanced Slater exchange gives a = mu/(2 k_F).
        const double slater = -kCx * electronic::internal::kCubeRootTwo * power;
        double ex = 0;
        double vx = 0;
        double unused = 0;
        attenuate_b88_spin(density, mu, slater, (4.0 / 3.0) * slater / density, 0, ex, vx, unused);
        const auto x = enhance(exchange, 0.004, q);
        const auto c = enhance(same_spin, 0.2, q);
        s.energy = ex * x.value + s.correlation * c.value;
        s.vrho = vx * x.value + s.potential * c.value;
        s.dq = ex * x.derivative + s.correlation * c.derivative;
        return s;
    };
    const auto a = channel(n.alpha, n.alpha13, aa);
    const auto b = n.alpha == n.beta && aa == bb ? a : channel(n.beta, n.beta13, bb);
    double corr = 0;
    double va = 0;
    double vb = 0;
    pw92_correlation<true, true>(n.alpha, n.beta, corr, va, vb);
    double pair = corr - (a.correlation + b.correlation);
    // Near full polarization the opposite-spin energy is O(minority).
    // Subtract the polarized limit analytically before scaling by dq/dsigma.
    // The radial difference of n*G_F is the integral of v_F over the
    // minority interval. Its midpoint error is O((minority/rho)^2) relative.
    const double small = std::min(n.alpha, n.beta);
    if (small < 1e-7 * rho)
    {
        const double t = small / rho;
        const double rs = radius / std::cbrt(rho);
        const double mid = radius / std::cbrt(rho - 0.5 * small);
        double p = 0;
        double f = 0;
        double stiffness = 0;
        double fm = 0;
        double radial = 0;
        pw92_G<true>(rs, kPW92_P, p, radial);
        pw92_G<true>(rs, kPW92_F, f, radial);
        pw92_G<true>(rs, kPW92_A, stiffness, radial);
        pw92_G<true>(mid, kPW92_F, fm, radial);
        const double delta = spin_interpolation_difference(t, std::log1p(-t));
        const double z = 1 - 2 * t;
        const double weight = 2 * t * (1 + z) * (1 + z * z);
        pair = small * (fm - mid * radial / 3) +
               rho * (delta * (f - p) + (1 + delta) * weight * (p - f - stiffness / 1.709921)) -
               (n.alpha > n.beta ? b.correlation : a.correlation);
    }
    const auto os = enhance(opposite_spin, 0.006, 0.5 * (a.q + b.q));
    const double da = a.dq + 0.5 * pair * os.derivative;
    const double db = b.dq + 0.5 * pair * os.derivative;
    return {(a.energy + b.energy + pair * os.value) * (total / rho),
            a.vrho + (va - a.potential) * os.value - (8.0 / 3.0) * da * a.q / n.alpha,
            b.vrho + (vb - b.potential) * os.value - (8.0 / 3.0) * db * b.q / n.beta,
            da * a.inverse,
            0,
            db * b.inverse};
}

// ── Public API ──────────────────────────────────────────────────────────

template <bool periodic>
XCOutput evaluate_point(XCType type, double rho_a, double rho_b, double sigma_aa, double sigma_ab, double sigma_bb,
                        bool rounded_pw92 = false)
{
    if (type < XCType::LSDA || type >= XCType::Custom)
        throw std::invalid_argument("XC: select a built-in kernel or supply an XcFunctional");

    if (internal::requires_tau(type))
        throw std::invalid_argument("XC: functional requires tau, use the batch interface");

    XCOutput out{};
    if (type == XCType::WB97X)
        return wb97x_semilocal(rho_a, rho_b, sigma_aa, sigma_bb);
    if (type == XCType::PW92 || type == XCType::SlaterPW92)
    {
        if (rho_a + rho_b < kSpinDensMin)
            return out;
        pw92_correlation<true, true>(rho_a, rho_b, out.energy_density, out.vrho_alpha, out.vrho_beta);
        if (type == XCType::SlaterPW92)
        {
            double ex = 0;
            double vx_a = 0;
            double vx_b = 0;
            slater_exchange(rho_a, rho_b, ex, vx_a, vx_b);
            out.energy_density += ex;
            out.vrho_alpha += vx_a;
            out.vrho_beta += vx_b;
        }
        return out;
    }
    if (type == XCType::PZ81)
    {
        const auto p = electronic::internal::pz81_point(rho_a, rho_b);
        out.energy_density = p.energy_density;
        out.vrho_alpha = p.vrho_alpha;
        out.vrho_beta = p.vrho_beta;
        return out;
    }
    double ra = rho_a;
    double rb = rho_b;
    double rho = ra + rb;

    if (rho < kRhoMin)
        return out;

    if (type == XCType::LSDA)
    {
        double ex = 0;
        double vx_a = 0;
        double vx_b = 0;
        slater_exchange(ra, rb, ex, vx_a, vx_b);

        double vc_a = 0;
        double vc_b = 0;
        const double fc = (ra + rb) * VwnSpin::correlation<true>(ra, rb, vc_a, vc_b);

        out.energy_density = ex + fc;
        out.vrho_alpha = (vx_a + vc_a);
        out.vrho_beta = (vx_b + vc_b);
    }
    else if (type == XCType::PADE)
    {
        // GTH Padé. The rho < kRhoMin early-out above already matches the
        // kernel cutoff, so vacuum stays the zero XCOutput.
        const detail::PadePoint p = detail::pade_lsd(ra, rb);
        out.energy_density = p.energy_density;
        out.vrho_alpha = p.vrho_a;
        out.vrho_beta = p.vrho_b;
    }
    else if (has_pbe_correlation(type))
    {
        // PBE family = PW92 LDA base + gradient corrections. Do NOT clamp
        // per-spin densities to kRhoMin here -- inflating rho_s = 0 to 1e-12
        // makes ds2_dsigma ~ 1/rho_s^{8/3} explode by O(1e30). Exchange has its
        // own rho_s < kRhoMin/2 cutoff, distinct from the correlation
        // screening. PBEsol: μ=10/81, β=0.046 (Perdew 2008). revPBE: κ=1.245,
        // μ/β as PBE (Zhang & Yang 1998). RPBE: κ/μ/β as PBE, exponential F_x
        // (Hammer et al. 1999).
        const auto params = pbe_parameters(type);

        double ra_pbe = ra;
        double rb_pbe = rb;

        double sa = sigma_aa;
        double sab = sigma_ab;
        double sb = sigma_bb;
        sa = std::max(sa, 0.0);
        sb = std::max(sb, 0.0);
        double s_ave = 0.5 * (sa + sb);
        sab = std::max(sab, -s_ave);
        sab = std::min(sab, +s_ave);

        const DensityPowers density(ra_pbe, rb_pbe);
        double ex_pbe_a = 0;
        double vrho_x_a = 0;
        double vsig_x_aa = 0;
        double ex_pbe_b = 0;
        double vrho_x_b = 0;
        double vsig_x_bb = 0;
        gga_exchange_spin<periodic>(ra_pbe, density.alpha13, sa, ex_pbe_a, vrho_x_a, vsig_x_aa, params);
        if (rb_pbe == ra_pbe && sb == sa)
        {
            // Identical point inputs have identical exchange outputs. Both
            // spin channels and the joint correlation remain represented.
            ex_pbe_b = ex_pbe_a;
            vrho_x_b = vrho_x_a;
            vsig_x_bb = vsig_x_aa;
        }
        else
        {
            gga_exchange_spin<periodic>(rb_pbe, density.beta13, sb, ex_pbe_b, vrho_x_b, vsig_x_bb, params);
        }

        double fc_pbe = 0;
        double vc_pbe_a = 0;
        double vc_pbe_b = 0;
        double vsig_c_aa = 0;
        double vsig_c_ab = 0;
        double vsig_c_bb = 0;
        pbe_correlation(density, sa, sab, sb, fc_pbe, vc_pbe_a, vc_pbe_b, vsig_c_aa, vsig_c_ab, vsig_c_bb, params.beta,
                        rounded_pw92);

        out.energy_density = ex_pbe_a + ex_pbe_b + fc_pbe;
        out.vrho_alpha = (vrho_x_a + vc_pbe_a);
        out.vrho_beta = (vrho_x_b + vc_pbe_b);
        out.vsigma_aa = (vsig_x_aa + vsig_c_aa);
        out.vsigma_ab = vsig_c_ab;
        out.vsigma_bb = (vsig_x_bb + vsig_c_bb);
    }
    else if (type == XCType::BLYP)
    {
        // Pure BLYP GGA: full B88 exchange + full LYP correlation.
        blyp_pure(ra, rb, sigma_aa, sigma_ab, sigma_bb, out);
    }
    else if (type == XCType::OptB88VdW)
    {
        optb88_vdw_semilocal(ra, rb, sigma_aa, sigma_bb, out);
    }
    else if (type == XCType::B3LYP)
    {
        b3lyp_semilocal(ra, rb, sigma_aa, sigma_ab, sigma_bb, out);
    }
    else if (type == XCType::CAMB3LYP)
    {
        cam_b3lyp_semilocal(ra, rb, sigma_aa, sigma_ab, sigma_bb, out);
    }
    else if (type == XCType::PBE0)
    {
        // PBE0 semi-local part only; HF-exchange admixture (alpha=0.25)
        // is added by the Fock builder.
        pbe0_semilocal(ra, rb, sigma_aa, sigma_ab, sigma_bb, out);
    }
    else if (type == XCType::B2PLYP)
    {
        // B2PLYP semi-local: 0.47*B88 + 0.73*LYP; HF a_x=0.53 by Fock
        // builder; PT2 a_c=0.27 by MP2 path after SCF.
        b2plyp_semilocal(ra, rb, sigma_aa, sigma_ab, sigma_bb, out);
    }

    return out;
}

} // namespace

XCOutput evaluate_xc(XCType type, double rho_a, double rho_b, double sigma_aa, double sigma_ab, double sigma_bb,
                     bool rounded_pw92, electronic::PbeEndpoint endpoint)
{
    if (endpoint != electronic::PbeEndpoint::Native)
    {
        if (!cpu::xc::internal::supports_endpoint(type, endpoint))
            throw std::invalid_argument("XC: LowDensity requires PBE");
        const auto v = electronic::internal::pbe_low_density(rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb);
        return {(rho_a + rho_b) * v.epsilon, v.va, v.vb, v.aa, v.ab, v.bb};
    }
    return evaluate_point<true>(type, rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb, rounded_pw92);
}

BuiltinXc::BuiltinXc(XCType type) : type_(type)
{
    using I = ATV::electronic::XcIngredients;
    if (type < XCType::LSDA || type >= XCType::Custom)
        throw std::invalid_argument("BuiltinXc: invalid built-in functional");
    if (internal::requires_tau(type))
    {
        ingredients_ = I::Rho | I::Sigma | I::Tau;
    }
    else if (is_gga(type))
    {
        ingredients_ = I::Rho | I::Sigma;
    }
}

bool BuiltinXc::supports(ATV::electronic::XcSpin spin, ATV::electronic::XcOrder order) const noexcept
{
    using namespace ATV::electronic;
    return (spin == XcSpin::Restricted || spin == XcSpin::Collinear) &&
           (order == XcOrder::Energy || order == XcOrder::First);
}

void BuiltinXc::evaluate_batch(const ATV::electronic::XcBatch& in, ATV::electronic::XcOrder order,
                               ATV::electronic::XcOutput& out) const
{
    using namespace ATV::electronic;
    if (type_ == XCType::M062X)
    {
        const bool restricted = in.spin == XcSpin::Restricted;
        const bool first = order == XcOrder::First;
        constexpr auto kernels = std::array{std::array{m06_batch<false, false>, m06_batch<false, true>},
                                            std::array{m06_batch<true, false>, m06_batch<true, true>}};
        kernels[static_cast<std::size_t>(restricted)][static_cast<std::size_t>(first)](in, out);
        return;
    }
    if (type_ == XCType::WB97M)
    {
        const bool restricted = in.spin == XcSpin::Restricted;
        const bool first = order == XcOrder::First;
        for (std::size_t i = 0; i < in.rho_alpha.size(); ++i)
        {
            const auto p = internal::wb97m::evaluate(restricted, first, in.rho_alpha[i], in.rho_beta[i], in.sigma_aa[i],
                                                     in.sigma_ab[i], in.sigma_bb[i], in.tau_alpha[i], in.tau_beta[i]);
            out.energy_density[i] = p.energy;
            if (first)
            {
                out.vrho_alpha[i] = p.vrho[0];
                out.vrho_beta[i] = p.vrho[1];
                out.vsigma_aa[i] = p.vsigma[0];
                out.vsigma_ab[i] = p.vsigma[1];
                out.vsigma_bb[i] = p.vsigma[2];
                out.vtau_alpha[i] = p.vtau[0];
                out.vtau_beta[i] = p.vtau[1];
            }
        }
        return;
    }
    if (type_ == XCType::PW92 && in.spin == XcSpin::Restricted)
    {
        // The total density is floored only in the unpolarized kernel.
        for (std::size_t i = 0; i < in.rho_alpha.size(); ++i)
        {
            const double rho = in.rho_alpha[i] + in.rho_beta[i];
            double energy = 0;
            double potential = 0;
            if (rho >= kSpinDensMin)
            {
                const double rs = std::cbrt(3 / (4 * units::pi * rho));
                double ec = 0;
                double radial = 0;
                pw92_G<true>(rs, kPW92_P, ec, radial);
                energy = rho * ec;
                potential = ec - rs * radial / 3;
            }
            out.energy_density[i] = energy;
            if (order == XcOrder::First)
                out.vrho_alpha[i] = out.vrho_beta[i] = potential;
        }
        return;
    }
    if (type_ == XCType::LSDA && in.spin == XcSpin::Restricted)
    {
        // At zero polarization only the paramagnetic VWN channel survives. The
        // VWN threshold applies to total rho and the Slater threshold to each
        // half-density. The scalar spin kernel uses a different vacuum
        // convention and floors both correlation inputs.
        constexpr auto para = electronic::internal::kVwnPara;
        for (std::size_t i = 0; i < in.rho_alpha.size(); ++i)
        {
            const double rho = in.rho_alpha[i] + in.rho_beta[i];
            double energy = 0;
            double potential = 0;
            if (rho >= kSpinDensMin)
            {
                const double root = std::cbrt(rho);
                const double x = std::sqrt(std::cbrt(3.0 / (4.0 * std::numbers::pi)) / root);
                const double ex = rho > 2 * kSpinDensMin ? -kCx * root : 0;
                const double ec = para.energy(x);
                energy = rho * (ex + ec);
                if (order == XcOrder::First)
                    potential = 4.0 / 3.0 * ex + ec - x / 6 * para.radial(x);
            }
            out.energy_density[i] = energy;
            if (order == XcOrder::First)
                out.vrho_alpha[i] = out.vrho_beta[i] = potential;
        }
        return;
    }
    const bool gga = is_gga(type_);
    for (std::size_t i = 0; i < in.rho_alpha.size(); ++i)
    {
        const auto point = evaluate_point<false>(type_, in.rho_alpha[i], in.rho_beta[i], gga ? in.sigma_aa[i] : 0,
                                                 gga ? in.sigma_ab[i] : 0, gga ? in.sigma_bb[i] : 0);
        out.energy_density[i] = point.energy_density;
        if (order == ATV::electronic::XcOrder::First)
        {
            out.vrho_alpha[i] = point.vrho_alpha;
            out.vrho_beta[i] = point.vrho_beta;
            if (gga)
            {
                out.vsigma_aa[i] = point.vsigma_aa;
                out.vsigma_ab[i] = point.vsigma_ab;
                out.vsigma_bb[i] = point.vsigma_bb;
            }
        }
    }
}

} // namespace ATV::cpu::xc
