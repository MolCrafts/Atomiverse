/// @file semiempirical/internal/dftb_gamma.h
/// @brief Elstner short-range γ (SCC charge kernel) — private.
///
/// Full γ is assembled as: \f[ \gamma_{AB}(R) = \frac{1}{R} -
/// S(\tau_A,\tau_B,R),\quad
///     \tau = \frac{16}{5} U = 3.2\,U \f]
/// with on-site \f$\gamma_{AA}=U_A\f$. The short-range piece \f$S\f$ is the
/// published Elstner form (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998),
/// DOI 10.1103/PhysRevB.58.7260, with the review-article sign convention).
///
/// **Not** Ohno–Klopman \f$1/\sqrt{R^2+\tau^2}\f$ — that form gives H₂O E² ≈
/// 0.65 eV instead of 0.496 eV at the same Δq.
///
/// Maths are evaluated in Hartree/Bohr then converted to the public eV/Å
/// surface used by MioSketch paths.
#pragma once

#include <algorithm>
#include <cmath>

#include "atomiverse/core/unit_constants.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_GAMMA_HD __host__ __device__
#else
#define ATV_GAMMA_HD
#endif

namespace ATV::semiempirical::internal::dftb_gamma
{

/// Thresholds (a.u.).
inline constexpr double kTolSameDist = 1.0e-5;
inline constexpr double kMinHubDiff = 0.3125e-5; // 0.3125 * 1e-5 Ha

// Combine the two unequal-exponent Slater terms before evaluating them.
// Separately they grow as (tauA - tauB)^-3 and lose digits on N-H bonds.
// For x = R (tauA + tauB)/2, z = R (tauA - tauB)/2 and w = (z/x)^2,
// S = exp(-x) f(x)/(16 R). The even functions below are cosh(z),
// sinh(z)/z and (z cosh(z) - sinh(z))/z^3. At |z| <= 1 the first
// omitted cosh term is at most 1/20!, and the other two are smaller.
template <bool Derivative>
ATV_GAMMA_HD inline double close_exponents(double r, double x, double z)
{
    const double w = (z / x) * (z / x);
    double term = 1.;
    double ch = 1.;
    double sh = 1.;
    double third = 1. / 3.;
    for (int k = 2; k <= 18; k += 2)
    {
        term *= (z * z) / (k * (k - 1));
        ch += term;
        sh += term / (k + 1);
        third += term / ((k + 1) * (k + 3));
    }
    const double a = 2 - 3 * w;
    const double b = 9 + w * (9 - w);
    const double c = (1 - w) * (3 + w);
    const double f = (16 + a * x) * ch + x * (b + c * x) * sh + x * x * x * third;
    const double scale = std::exp(-x) / (16 * r);
    if constexpr (Derivative)
    {
        // At fixed exponents d(x sh)/dx = ch and d(x^3 third)/dx = x^2 sh.
        const double df = (a + b + c * x) * ch + x * ((16 + a * x) * w + c + x) * sh;
        return scale * (x * df - (1 + x) * f) / r;
    }
    return scale * f;
}

/// Short-range piece `expGamma` [Ha]. Full off-site γ = 1/R − expGamma; on-site
/// is handled as U outside.
ATV_GAMMA_HD inline double exp_gamma_au(double rab, double Ua, double Ub)
{
    const double tauA = 3.2 * Ua;
    const double tauB = 3.2 * Ub;
    if (rab < kTolSameDist)
    {
        if (std::abs(Ua - Ub) < kMinHubDiff)
            return -0.5 * (Ua + Ub);
        return -0.5 * ((tauA * tauB) / (tauA + tauB) +
                       (tauA * tauB) * (tauA * tauB) / ((tauA + tauB) * (tauA + tauB) * (tauA + tauB)));
    }
    if (std::abs(Ua - Ub) < kMinHubDiff)
    {
        const double tauMean = 0.5 * (tauA + tauB);
        return std::exp(-tauMean * rab) * (1.0 / rab + 0.6875 * tauMean + 0.1875 * rab * tauMean * tauMean +
                                           0.02083333333333333333 * rab * rab * tauMean * tauMean * tauMean);
    }
    const double z = .5 * (tauA - tauB) * rab;
    if (std::abs(z) <= 1.)
        return close_exponents<false>(rab, .5 * (tauA + tauB) * rab, z);
    auto sub = [](double r, double t1, double t2) {
        const double t1s = t1 * t1;
        const double t2s = t2 * t2;
        const double d = t1s - t2s;
        const double d2 = d * d;
        const double d3 = d2 * d;
        return std::exp(-t1 * r) * ((0.5 * t2s * t2s * t1 / d2) - (t2s * t2s * t2s - 3.0 * t2s * t2s * t1s) / (r * d3));
    };
    return sub(rab, tauA, tauB) + sub(rab, tauB, tauA);
}

/// d(expGamma)/dR [Ha/Bohr].
ATV_GAMMA_HD inline double exp_gamma_prime_au(double rab, double Ua, double Ub)
{
    if (rab < kTolSameDist)
        return 0.0;
    const double tauA = 3.2 * Ua;
    const double tauB = 3.2 * Ub;
    if (std::abs(Ua - Ub) < kMinHubDiff)
    {
        const double tauMean = 0.5 * (tauA + tauB);
        const double s = 1.0 / rab + 0.6875 * tauMean + 0.1875 * rab * tauMean * tauMean +
                         0.02083333333333333333 * rab * rab * tauMean * tauMean * tauMean;
        const double sp = -1.0 / (rab * rab) + 0.1875 * tauMean * tauMean +
                          2.0 * 0.02083333333333333333 * rab * tauMean * tauMean * tauMean;
        return -tauMean * std::exp(-tauMean * rab) * s + std::exp(-tauMean * rab) * sp;
    }
    const double z = .5 * (tauA - tauB) * rab;
    if (std::abs(z) <= 1.)
        return close_exponents<true>(rab, .5 * (tauA + tauB) * rab, z);
    auto sub_prime = [](double r, double t1, double t2) {
        const double t1s = t1 * t1;
        const double t2s = t2 * t2;
        const double d = t1s - t2s;
        const double d2 = d * d;
        const double d3 = d2 * d;
        const double f = (0.5 * t2s * t2s * t1 / d2) - (t2s * t2s * t2s - 3.0 * t2s * t2s * t1s) / (r * d3);
        const double fp = (t2s * t2s * t2s - 3.0 * t2s * t2s * t1s) / (r * r * d3);
        return -t1 * std::exp(-t1 * r) * f + std::exp(-t1 * r) * fp;
    };
    return sub_prime(rab, tauA, tauB) + sub_prime(rab, tauB, tauA);
}

/// Full γ_AB [Ha] at R [Bohr], U [Ha]. On-site → U_A (caller a==b).
ATV_GAMMA_HD inline double gamma_au(double r_bohr, double ua_ha, double ub_ha)
{
    if (r_bohr < kTolSameDist)
        return ua_ha; // identical-atom onsite; hetero R≈0 rare
    return 1.0 / r_bohr - exp_gamma_au(r_bohr, ua_ha, ub_ha);
}

/// ∂γ/∂R [Ha/Bohr].
ATV_GAMMA_HD inline double dgamma_dr_au(double r_bohr, double ua_ha, double ub_ha)
{
    if (r_bohr < kTolSameDist)
        return 0.0;
    return -1.0 / (r_bohr * r_bohr) - exp_gamma_prime_au(r_bohr, ua_ha, ub_ha);
}

/// Full γ_AB [eV] at R [Å], U [eV].
ATV_GAMMA_HD inline double gamma_eV(double r_A, double ua_eV, double ub_eV)
{
    if (r_A < 1e-12)
        return ua_eV;
    const double r = r_A * units::kAngstromInBohr;
    const double ua = ua_eV * units::kEvInHartree;
    const double ub = ub_eV * units::kEvInHartree;
    return gamma_au(r, ua, ub) * units::kHartreeInEv;
}

/// ∂γ/∂R [eV/Å].
ATV_GAMMA_HD inline double dgamma_dr_eV(double r_A, double ua_eV, double ub_eV)
{
    if (r_A < 1e-12)
        return 0.0;
    const double r = r_A * units::kAngstromInBohr;
    const double ua = ua_eV * units::kEvInHartree;
    const double ub = ub_eV * units::kEvInHartree;
    // dγ_eV/dR_Å = (dγ_Ha/dR_Bohr) * (dR_Bohr/dR_Å) * (eV/Ha)
    return dgamma_dr_au(r, ua, ub) * units::kAngstromInBohr * units::kHartreeInEv;
}

#undef ATV_GAMMA_HD
} // namespace ATV::semiempirical::internal::dftb_gamma
