/// @file electronic/internal/pbe_libxc722.h
/// @brief Polarized PBE first partials at LibXC 7.2.2 sanitized arguments.
#pragma once
#include "atomiverse/electronic/pbe_parameters.h"
#include "atomiverse/electronic/vwn5_endpoint.h"
#include <cfloat>

namespace ATV::electronic::internal {
#if defined(__CUDACC__) || defined(__HIPCC__)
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

// Adapted from glibc 2.39 sysdeps/ieee754/dbl-64/s_log1p.c and s_expm1.c.
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
inline constexpr double kEndpointLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kEndpointLn2Lo = 1.90821492927058770002e-10;

// A one-ulp change in PW92 or the majority spin logarithm is amplified
// by the minority phi derivative. Preserve the residual of 1+x when
// reducing it to 2^k (1+f), with 1+f between sqrt(1/2) and sqrt(2).
ATV_PBE_HD inline double endpoint_log1p(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (x <= -1 || !std::isfinite(x))
        return std::log1p(x);
    int k = 0;
    double f = x, correction = 0;
    if (x < -0.2928932188134525 || x > 0.4142135623730951) {
        const double u = 1 + x;
        double m = std::frexp(u, &k);
        correction = (u >= 2 ? 1 - (u - x) : x - (u - 1)) / u;
        if (m < 0.7071067811865476) {
            m *= 2;
            --k;
        }
        f = m - 1;
    }
    const double s = f / (2 + f), z = s * s, z2 = z * z, z4 = z2 * z2;
    const double r =
        z * 6.666666666666735130e-01
        + z2 * (3.999999999940941908e-01 + z * 2.857142874366239149e-01)
        + z4 * (2.222219843214978396e-01 + z * 1.818357216161805012e-01)
        + z4 * z2 * (1.531383769920937332e-01 + z * 1.479819860511658591e-01);
    const double half_square = 0.5 * f * f;
    return k * kEndpointLn2Hi
           - ((half_square
               - (s * (half_square + r) + (k * kEndpointLn2Lo + correction)))
              - f);
#else
    return std::log1p(x);
#endif
}

// PBE uses 1-exp(y). For k <= -2 the oracle rounds the reduced
// exponential before scaling by 2^k and subtracting one. Using exp(y)
// directly can round to the opposite side of the final midpoint.
struct PbeExponential {
    double value, minus_one;
};

ATV_PBE_HD inline PbeExponential pbe_exponential(double y) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr double ln2 = kEndpointLn2Hi + kEndpointLn2Lo;
    if (y > -56 * ln2 && y < 19.5 * ln2) {
        const int k = static_cast<int>(y / ln2 + std::copysign(0.5, y));
        const double hi = y - k * kEndpointLn2Hi, lo = k * kEndpointLn2Lo;
        const double x = hi - lo, c = (hi - x) - lo;
        const double h = 0.5 * x, z = x * h, z2 = z * z;
        const double r =
            1 - z * 3.33333333333331316428e-02
            + z2 * (1.58730158725481460165e-03 - z * 7.93650757867487942473e-05)
            + z2 * z2
                  * (4.00821782732936239552e-06
                     - z * 2.01099218183624371326e-07);
        const double t = 3 - r * h;
        const double e = z * ((r - t) / (6 - x * t));
        const double error = x * (e - c) - c;
        const double residual = error - z;

        // The spin derivative needs exp(y) rounded independently. Retain
        // the low bits of 1+x and x²/2 before adding the smaller terms.
        const double base = 1 + x;
        const double tail = (1 - base) + x;
        const double value =
            std::ldexp(base + ((tail + z) + (std::fma(h, x, -z) - error)), k);
        double minus_one;
        if (k == 0)
            minus_one = x - (x * e - z);
        else if (k == -1)
            minus_one = 0.5 * (x - residual) - 0.5;
        else if (k == 1)
            minus_one = x < -0.25 ? -2 * (residual - (x + 0.5))
                                  : 1 + 2 * (x - residual);
        else if (k < 0)
            minus_one = std::ldexp(1 - (residual - x), k) - 1;
        else
            minus_one =
                std::ldexp((1 - std::ldexp(1., -k)) - (residual - x), k);
        return {value, minus_one};
    }
#endif
    return {std::exp(y), std::expm1(y)};
}

struct PW92Params {
    double A_mod, A_original, alpha1, beta1, beta2, beta3, beta4;
};

// Paramagnetic (Table I, ζ = 0)
inline constexpr PW92Params kPW92_P = {0.0310907, 0.031091, 0.21370, 7.5957,
                                       3.5876,    1.6382,   0.49294};
// Ferromagnetic (Table I, ζ = 1)
inline constexpr PW92Params kPW92_F = {0.01554535, 0.015545, 0.20548, 14.1189,
                                       6.1977,     3.3662,   0.62517};
// Spin-stiffness -α_c (Table I, "α_c" row, stored as positive G; negated when used)
inline constexpr PW92Params kPW92_A = {0.0168869, 0.016887, 0.11125, 10.357,
                                       3.6231,    0.88026,  0.49671};

// Carry r_s dG/dr_s directly. The small 1/Q tail needs log1p.
struct Pw92Value {
    double g, radial;
};
ATV_PBE_HD inline Pw92Value pw92_log1p(double r, double root, PW92Params p) {
    const double a = 2 * p.A_mod;
    const double x = p.beta1 * root, y = p.beta2 * r, z = p.beta3 * (r * root),
                 w = p.beta4 * (r * r);
    const double sum =
        p.A_mod == kPW92_P.A_mod
            ? w + z + y + x
            : (p.A_mod == kPW92_F.A_mod ? w + x + z + y : w + z + x + y);
    const double q = a * sum, dq = a * (0.5 * x + y + 1.5 * z + 2 * w);
    const double l = endpoint_log1p((1 / a) / sum), t = p.alpha1 * r;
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
    constexpr double power = 4. / 3, norm = 1.92366105093153631976;
    const double up = power * (p < .5 ? std::log(u) : endpoint_log1p(z));
    const double down = power * (q < .5 ? std::log(v) : endpoint_log1p(-z));
    // The same cancellation also amplifies rounding in f through PW92.
    const auto up_exp = pbe_exponential(up), down_exp = pbe_exponential(down);
    const double f = norm * (up_exp.minus_one + down_exp.minus_one);
    // Differentiate the same log1p expression on the majority branch.
    // Replacing exp(up)/(1+z) by cbrt(p) loses bits in the PBE cancellation.
    const double df = norm
                      * ((p >= .5 ? power * up_exp.value / (1 + z) : 0)
                         - (q >= .5 ? power * down_exp.value / (1 - z) : 0));
    // At most one spin fraction is below 1/2. Keep its direct derivative
    // separate until after applying the PW92 product rule.
    const double minority = norm
                            * ((p < .5 && p > DBL_EPSILON ? power * U : 0)
                               - (q < .5 && q > DBL_EPSILON ? power * V : 0));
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
    const double spin = (minority * (z4 * gap) - offset * minority)
                        - offset * df + (z4 * gap) * df
                        + 4 * (z * z * z) * (f * gap);

    // LibXC f_pbe_p_dev combines PW92 and H inside a single logarithm.
    // Keep the two phi derivatives separate through the product rule.
    constexpr double gamma = 0.031090690869654895034,
                     beta = kPbeParameters.beta;
    const double phi2 = phi * phi, phi3 = phi2 * phi, scale = phi3 * gamma;
    const double inverse = (1 / gamma) * (1 / phi3), y = ec * inverse;
    const auto forward = pbe_exponential(y), backward = pbe_exponential(-y);
    const double e = backward.minus_one, ratio = -forward.minus_one;
    const double coefficient = (beta * (1 / gamma)) / e;
    const double reduced = (1 / rs) * (0.0393725328092147864 * (1 / phi2));
    const double xt2 = (n13 / (n * n * n)) * (aa + 2 * ab + bb);
    const double t = reduced * xt2;
    const double polynomial = t + coefficient * (t * t);
    const double denom = 1 + coefficient * polynomial;
    const double inv = 1 / denom, inv2 = 1 / (denom * denom);
    const double arg = ratio * inv, logterm = endpoint_log1p(-arg);
    const double corr = scale * logterm, weight = scale * (1 / (1 - arg));
    const double slope = (1 + 2 * coefficient * t) * (coefficient * inv2);
    const double ht = slope * (ratio * weight);
    const double expy = forward.value;
    // Both -expm1(y) and expm1(-y) have spin derivative -exp(±y) dy/dz.
    // Keep LibXC's product order for the two spin fractions.
    const auto spin_derivative = [&](double exponential) {
        const double inv_phi4 = 1 / (phi2 * phi2);
        const double phi_weight =
            1.5 * (inv_phi4 * ((1 / gamma) * exponential));
        return 1.5 * du * ec * (1 / gamma) * exponential * inv_phi4
               - spin * (inverse * exponential) - phi_weight * (dv * ec);
    };
    const double dratio = spin_derivative(expy);
    const double dc = -spin_derivative(backward.value)
                      * ((beta * (1 / gamma)) * (1 / (e * e)));
    // tp2_dev_k and pbe_H_g_dev_k differentiate t and the coefficient
    // separately. Factoring out t changes rounding before cancellation.
    const double gradient_scale = 0.0393725328092147864 * (1 / phi3);
    const double dt = ((dv * (1 / rs)) * gradient_scale) * xt2
                      - (du * (gradient_scale * (1 / rs))) * xt2;
    const double dinv =
        -dt * slope + inv2 * (-coefficient * (dc * (t * t)) - dc * polynomial);
    const double prefactor = 1.5 * (logterm * gamma);
    // Retain LibXC's product rule even when denom rounds to one. Reducing
    // to PW92 there loses the rounding of the large minority phi terms.
    const double polarized = du * (prefactor * phi2) - prefactor * (dv * phi2)
                             - (dratio * inv + ratio * dinv) * weight;
    const double dec = weight
                       * (inverse * expy * inv
                          + ratio * inv2 * (1 + 2 * coefficient * t) * t
                                * coefficient * (1 + 1 / e) * inverse);
    const double common = corr - (dec * radial + 7 * ht * t) / 3;
    // work_gga_vxc_pol applies dt/dsigma before the logarithm's weight.
    // Reusing ht here loses an ulp before cancellation with exchange.
    const double ds = (reduced * slope) * (ratio * weight) * (n13 / (n * n));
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
