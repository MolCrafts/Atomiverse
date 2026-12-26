/// @file electronic/internal/pbe_libxc722.h
/// @brief Polarized PBE first partials at LibXC 7.2.2 sanitized arguments.
#pragma once
#include "atomiverse/electronic/pbe_parameters.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <cfloat>

namespace ATV::electronic::internal {
#ifdef __CUDACC__
#define ATV_PBE_HD __host__ __device__
#else
#define ATV_PBE_HD
#endif

// LibXC's rounded products enter a cancellation between the two spin
// partials at the minority floor. Keep native kernels' contraction settings.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

// Positive finite arguments only. Use the oracle's root rounding even
// when a statically linked math library overrides cbrt. The last bit of
// phi is amplified by the minority derivative near full polarization.
// Adapted from glibc 2.39 sysdeps/ieee754/dbl-64/s_cbrt.c (__cbrt).
// Copyright (C) 1997-2024 Free Software Foundation, Inc.
// Distributed here under GPL-2.0-only per LGPL-2.1 section 3.
ATV_PBE_HD inline double endpoint_cbrt(double value) {
    int exponent;
    const double m = std::frexp(value, &exponent);
    double root = 0.784932344976639262 - 0.145263899385486377 * m;
    root = -1.83469277483613086 + root * m;
    root = 2.44693122563534430 + root * m;
    root = -2.11499494167371287 + root * m;
    root = 1.50819193781584896 + root * m;
    root = 0.354895765043919860 + root * m;
    const double cube = root * root * root;
    constexpr double two_thirds = 1.5874010519681994748;
    constexpr double factor[] = {1 / two_thirds, 1 / kCubeRootTwo, 1,
                                 kCubeRootTwo, two_thirds};
    return std::ldexp(root * (cube + 2 * m) / (2 * cube + m)
                          * factor[2 + exponent % 3],
                      exponent / 3);
}

struct PW92Params {
    double A, alpha1, beta1, beta2, beta3, beta4;
};

// Paramagnetic (Table I, ζ = 0)
inline constexpr PW92Params kPW92_P = {0.0310907, 0.21370, 7.5957,
                                       3.5876,    1.6382,  0.49294};
// Ferromagnetic (Table I, ζ = 1)
inline constexpr PW92Params kPW92_F = {0.01554535, 0.20548, 14.1189,
                                       6.1977,     3.3662,  0.62517};
// Spin-stiffness -α_c (Table I, "α_c" row, stored as positive G; negated when used)
inline constexpr PW92Params kPW92_A = {0.0168869, 0.11125, 10.357,
                                       3.6231,    0.88026, 0.49671};

// Carry r_s dG/dr_s directly. The small 1/Q tail needs log1p.
struct Pw92Value {
    double g, radial;
};
ATV_PBE_HD inline Pw92Value pw92_log1p(double r, double root, PW92Params p) {
    const double a = 2 * p.A;
    const double x = p.beta1 * root, y = p.beta2 * r, z = p.beta3 * (r * root),
                 w = p.beta4 * (r * r);
    const double sum = p.A == kPW92_P.A
                           ? w + z + y + x
                           : (p.A == kPW92_F.A ? w + x + z + y : w + z + x + y);
    const double q = a * sum, dq = a * (0.5 * x + y + 1.5 * z + 2 * w);
    const double l = std::log1p((1 / a) / sum), t = p.alpha1 * r;
    return {(-a * p.alpha1 * r - a) * l,
            -a * (t * l - (1 + t) * dq / (q * (1 + q)))};
}

// LibXC xchan uses the spin radius and sigma/rho^(8/3). Retain that
// scaling because the exchange and correlation sigma terms nearly cancel.
struct SpinExchange {
    double energy, potential, sigma;
};
ATV_PBE_HD inline SpinExchange pbe722_exchange(double r, double sigma) {
    if (r <= kSpinDensityFloor)
        return {};
    constexpr double mu = kPbeParameters.mu, k = kPbeParameters.kappa;
    constexpr double gradient = 0.016455307846020557507;
    const double root = endpoint_cbrt(r);
    const double rs = 0.62035049089940001667 * (1 / root);
    const double lda = -0.57725209733868987435 / rs;
    const double t = (root / (r * r * r)) * sigma;
    const double x = mu * (gradient * t), den = k + x;
    const double fx = 1 + x * k / den;
    const double slope = lda * (gradient * ((k * k * mu) * (1 / (den * den))));
    return {lda * fx * r, (4. / 3) * lda * fx - (8. / 3) * t * slope,
            (root / (r * r)) * slope};
}

struct PbeSpinValue {
    double epsilon, va, vb, aa, ab, bb;
};

// See LibXC 7.2.2 gga.c and work_gga_vxc_pol for IDs 101 and 130.
// Derivatives are of n epsilon at sanitized inputs, without the outer Jacobian.
ATV_PBE_HD inline PbeSpinValue pbe_libxc722(double a, double b, double aa,
                                            double ab, double bb,
                                            PbeSpinValue* exchange = nullptr) {
    constexpr double d = kSpinDensityFloor, s = 1.0000000000000027e-20;
    if (a + b < d) {
        if (exchange)
            *exchange = {};
        return {};
    }
    a = std::fmax(a, d);
    b = std::fmax(b, d);
    aa = std::fmax(aa, s * s);
    bb = std::fmax(bb, s * s);
    const double m = (aa + bb) * 0.5;
    ab = std::fmin(m, std::fmax(-m, ab));
    if (aa + 2 * ab + bb < 16 * DBL_EPSILON * m)
        ab = -m * (1 - 8 * DBL_EPSILON);
    if (aa - 2 * ab + bb < 16 * DBL_EPSILON * m)
        ab = m * (1 - 8 * DBL_EPSILON);
    const double n = a + b;
    const auto [ea, va, sa] = pbe722_exchange(a, aa);
    const auto [eb, vb, sb] = pbe722_exchange(b, bb);
    const double ex = (ea + eb) / n;
    if (exchange)
        *exchange = {ex, va, vb, sa, 0, sb};

    // Keep the two spin fractions independent of z to retain minority bits.
    const double inv_n = 1 / n, z = (a - b) * inv_n, p = (2 * inv_n) * a,
                 q = (2 * inv_n) * b;
    const double u = std::fmax(p, DBL_EPSILON), v = std::fmax(q, DBL_EPSILON);
    const double U = endpoint_cbrt(u), V = endpoint_cbrt(v);
    const double phi = (u / U + v / V) * 0.5;
    const double du = p > DBL_EPSILON ? (2. / 3) * (1 / U) : 0,
                 dv = q > DBL_EPSILON ? (2. / 3) * (1 / V) : 0;
    // LibXC f_zeta_dev uses log1p on the majority branch to avoid losing
    // the quadratic spin correction around the unpolarized limit.
    const double up =
        std::expm1((4. / 3) * (p < .5 ? std::log(u) : std::log1p(z)));
    const double down =
        std::expm1((4. / 3) * (q < .5 ? std::log(v) : std::log1p(-z)));
    constexpr double norm = 1.92366105093153631976;
    const double f = norm * (up + down);
    const double df = norm * (4. / 3)
                      * ((p > DBL_EPSILON ? U : 0) - (q > DBL_EPSILON ? V : 0));
    const double n13 = endpoint_cbrt(n);
    const double rs = 0.62035049089940001667 * (1 / n13), root = std::sqrt(rs);
    const auto P = pw92_log1p(rs, root, kPW92_P);
    const auto F = pw92_log1p(rs, root, kPW92_F);
    const auto A = pw92_log1p(rs, root, kPW92_A);
    constexpr double stiffness = 0.58482236226346462073;
    const double z4 = z * z * z * z, offset = stiffness * A.g;
    const double gap = -P.g + F.g + offset;
    const double ec = P.g - f * offset + f * (z4 * gap);
    const double radial =
        P.radial
        + f * ((F.radial - P.radial) * z4 - stiffness * A.radial * (1 - z4));
    const double spin = df * (z4 * gap - offset) + 4 * z * z * z * f * gap;

    // LibXC f_pbe_p_dev combines PW92 and H inside a single logarithm.
    // Keep the two phi derivatives separate through the product rule.
    constexpr double gamma = 0.031090690869654895034,
                     beta = kPbeParameters.beta;
    const double phi2 = phi * phi, phi3 = phi2 * phi, scale = phi3 * gamma;
    const double inverse = (1 / gamma) * (1 / phi3), y = ec * inverse;
    const double e = std::expm1(-y), ratio = -std::expm1(y);
    const double coefficient = (beta * (1 / gamma)) / e;
    const double reduced = (1 / rs) * (0.0393725328092147864 * (1 / phi2));
    const double dt = reduced * (n13 / (n * n * n));
    const double t = (aa + 2 * ab + bb) * dt;
    const double polynomial = t + coefficient * (t * t);
    const double denom = 1 + coefficient * polynomial;
    const double inv = 1 / denom, inv2 = 1 / (denom * denom);
    const double arg = ratio * inv, logterm = std::log1p(-arg);
    const double corr = scale * logterm, weight = scale * (1 / (1 - arg));
    const double ht =
        (1 + 2 * coefficient * t) * (coefficient * inv2) * (ratio * weight);
    const double expy = std::exp(y);
    const double phi_weight =
        1.5 * ((1 / (phi2 * phi2)) * ((1 / gamma) * expy));
    const double dratio =
        1.5 * du * ec * (1 / gamma) * expy * (1 / (phi2 * phi2))
        - spin * (inverse * expy) - phi_weight * (dv * ec);
    const double dy = inverse * (spin - 1.5 * ec * (du - dv) / phi);
    const double dc = coefficient * (1 + 1 / e) * dy;
    const double dinv = -inv2 * (1 + 2 * coefficient * t)
                        * (t * dc - coefficient * t * (du - dv) / phi);
    const double prefactor = 1.5 * (logterm * gamma);
    // In the uniform limit H = beta phi^3 t + O(t^2) with t proportional
    // to phi^-2. Once its denominator rounds to unity, avoid subtracting
    // two large phi derivatives to recover the finite PW92 spin term.
    const double polarized =
        denom == 1 ? spin + 0.5 * beta * phi2 * t * (du - dv)
                   : du * (prefactor * phi2) - prefactor * (dv * phi2)
                         - (dratio * inv + ratio * dinv) * weight;
    const double dec = weight
                       * (inverse * expy * inv
                          + ratio * inv2 * (1 + 2 * coefficient * t) * t
                                * coefficient * (1 + 1 / e) * inverse);
    const double common = corr - (dec * radial + 7 * ht * t) / 3;
    const double ds = (reduced * ht) * (n13 / (n * n));
    return {ex + corr,
            va + common + q * polarized,
            vb + common - p * polarized,
            sa + ds,
            2 * ds,
            sb + ds};
}
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#endif
#undef ATV_PBE_HD
} // namespace ATV::electronic::internal
