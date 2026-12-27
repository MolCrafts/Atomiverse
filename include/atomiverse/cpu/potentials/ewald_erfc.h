/// @file cpu/potentials/ewald_erfc.h
/// @brief Real-space Ewald pair factors erfc(αr)/r and its force factor,
///        evaluated analytically with portable xsimd batches.
///
/// For x < 1.25, erfc is a vectorized port of FreeBSD msun `s_erf.c` (fdlibm) `erfc`,
/// via the Rust `libm` 0.2.16 transcription `src/math/erf.rs`; coefficients
/// and interval boundaries below 1.25 are unchanged:
///
///     Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
///     Developed at SunPro, a Sun Microsystems, Inc. business.
///     Permission to use, copy, modify, and distribute this
///     software is freely granted, provided that this notice
///     is preserved.
///
/// Only x ≥ 0 is handled (x = αr). The large-x
/// branch multiplies by an e^{−x²} that is evaluated once and shared with
/// the force factor, exp(−x²) = exp(−z²)·exp((z−x)(z+x)) with z = x
/// truncated to its high word (fdlibm's own split, so z² is exact and the
/// argument carries no rounding error). A single Chebyshev interpolant
/// replaces both fdlibm tails. The three intervals are selected
/// per lane, a branch skipped when no lane of the batch needs it.
///
/// This replaces the linear-in-r² `ErfcTable` (relative error ≈ 4e-6 on a
/// partially cancelling real-space sum) and matches the CUDA kernels'
/// erfcx(x)·e^{−x²} to rounding.
#pragma once

#include <bit>
#include <cstdint>

#include <xsimd/xsimd.hpp>

namespace ATV {
namespace cpu {
namespace md {

/// @brief erfc(x) and e^{−x²} of one batch, x ≥ 0 (dimensionless).
/// @param x     Arguments, ≥ 0, finite.
/// @param inv_x 1/x (any value where x < 1.25); the caller usually has it.
/// @param[out] erfc_x erfc(x).
/// @param[out] exp_m  e^{−x²}.
template <class Batch>
inline void ewald_erfc_exp(const Batch& x, const Batch& inv_x, Batch& erfc_x,
                           Batch& exp_m) {
    using B = Batch;
    // fdlibm coefficients (s_erf.c).
    constexpr double erx = 8.45062911510467529297e-01;
    constexpr double pp0 = 1.28379167095512558561e-01,
                     pp1 = -3.25042107247001499370e-01,
                     pp2 = -2.84817495755985104766e-02,
                     pp3 = -5.77027029648944159157e-03,
                     pp4 = -2.37630166566501626084e-05;
    constexpr double qq1 = 3.97917223959155352819e-01,
                     qq2 = 6.50222499887672944485e-02,
                     qq3 = 5.08130628187576562776e-03,
                     qq4 = 1.32494738004321644526e-04,
                     qq5 = -3.96022827877536812320e-06;
    constexpr double pa0 = -2.36211856075265944077e-03,
                     pa1 = 4.14856118683748331666e-01,
                     pa2 = -3.72207876035701323847e-01,
                     pa3 = 3.18346619901161753674e-01,
                     pa4 = -1.10894694282396677476e-01,
                     pa5 = 3.54783043256182359371e-02,
                     pa6 = -2.16637559486879084300e-03;
    constexpr double qa1 = 1.06420880400844228286e-01,
                     qa2 = 5.40397917702171048937e-01,
                     qa3 = 7.18286544141962662868e-02,
                     qa4 = 1.26171219808761642112e-01,
                     qa5 = 1.36370839120290507362e-02,
                     qa6 = 1.19844998467991074170e-02;
    // fdlibm compares the high word: 0x3feb0000 (0.84375), 0x3fd00000
    // (0.25) and 0x3ff40000 (1.25).
    const double lim_near = 0.84375;
    const double lim_quarter = 0.25;
    const double lim_one = 1.25;
    const B high_word_mask(std::bit_cast<double>(0xffffffff00000000ULL));

    // e^{−x²} with an exact z² (z = x with the low word cleared) and the
    // small remainder d = (z − x)(z + x), |d| < 2^-19 x², by its series.
    const B z = xsimd::bitwise_and(x, high_word_mask);
    const B d = (z - x) * (z + x);
    const B ez = xsimd::exp(-(z * z));
    exp_m =
        ez
        * (B(1.0)
           + d
                 * (B(1.0)
                    + d * (B(0.5) + d * (B(1.0 / 6.0) + d * B(1.0 / 24.0)))));

    B out(0.0);
    const auto in_near = x < B(lim_near);
    const auto in_mid = (x >= B(lim_near)) && (x < B(lim_one));
    const auto in_far = x >= B(lim_one);
    if (xsimd::any(in_near)) {
        const B zz = x * x;
        const B r = pp0 + zz * (pp1 + zz * (pp2 + zz * (pp3 + zz * pp4)));
        const B s =
            1.0 + zz * (qq1 + zz * (qq2 + zz * (qq3 + zz * (qq4 + zz * qq5))));
        const B y = r / s;
        const B small = B(1.0) - (x + x * y);
        const B large = B(0.5) - (x - B(0.5) + x * y);
        out = xsimd::select(
            in_near, xsimd::select(x < B(lim_quarter), small, large), out);
    }
    if (xsimd::any(in_mid)) {
        const B s = x - B(1.0);
        const B p =
            pa0
            + s
                  * (pa1
                     + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
        const B q =
            1.0
            + s
                  * (qa1
                     + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
        out = xsimd::select(in_mid, B(1.0 - erx) - p / q, out);
    }
    if (xsimd::any(in_far)) {
        // Interpolate x exp(x²) erfc(x) in t = 2.5/x - 1 on [-1,1].
        // Power coefficients in ascending order, generated at 65 digits
        // with mpmath.chebyfit (32 Chebyshev nodes). Keep unused lanes
        // inside the interval even if their reciprocal is infinite.
        constexpr double c[] = {
            0.527015910152859,       -0.06234499271664226,
            -0.012669720240560078,   0.010589532707092834,
            -0.003054184637974746,   -0.0001187981577015867,
            0.000631033600228149,    -0.0003695809306358977,
            0.00010533237137370243,  1.4795756876742018e-05,
            -3.8122145927908e-05,    2.5568258777400146e-05,
            -9.748257553049723e-06,  5.343755831033109e-07,
            2.5417231875433074e-06,  -2.3996441341533867e-06,
            1.3138050230681653e-06,  -4.1845453451842633e-07,
            -2.1575777299235898e-08, 2.0999018106809587e-07,
            -2.6767116081002675e-07, 1.0839454194971985e-07,
            8.864764369790273e-08,   -2.2905992798226374e-08,
            -1.06477373566736e-07,   1.2122456087500759e-08,
            9.615133015637123e-08,   -3.1937455824810806e-08,
            -3.581787094272021e-08,  1.7010433479797724e-08,
            4.929156958243431e-09,   -2.859998086652282e-09};
        const B inv = xsimd::select(in_far, inv_x, B(0.5));
        const B t = B(2.5) * inv - B(1.0);
        // Four independent Horner chains in t^4 shorten the dependency path.
        const B t2 = t * t;
        const B t4 = t2 * t2;
        B p0(c[28]), p1(c[29]), p2(c[30]), p3(c[31]);
        for (int i = 24; i >= 0; i -= 4) {
            p0 = c[i] + t4 * p0;
            p1 = c[i + 1] + t4 * p1;
            p2 = c[i + 2] + t4 * p2;
            p3 = c[i + 3] + t4 * p3;
        }
        const B scaled = (p0 + t * p1) + t2 * (p2 + t * p3);
        const B tail = exp_m * scaled * inv;
        out = xsimd::select(in_far, tail, out);
    }
    erfc_x = out;
}

/// @brief Real-space Ewald factors of n pair distances.
///
/// e[k] = erfc(α r_k)/r_k [1/Å] and f[k] = (erfc(α r_k) + (2/√π) α r_k
/// e^{−α² r_k²}) / r_k³ [1/Å³], so that, with qq = k_e q_i q_j, the pair
/// energy is qq·e[k] and the force on i is qq·f[k]·(r_i − r_j) (LAMMPS
/// `fpair` convention).
///
/// @param r2    Squared distances [Å²], > 0, readable up to the next
///              multiple of the batch width (`ewald_batch_width()`).
/// @param n     Pair count.
/// @param alpha Ewald α [1/Å].
/// @param[out] e,f Same padded length as @p r2; padding lanes are written.
inline void ewald_pair_factors(const double* r2, int n, double alpha, double* e,
                               double* f) {
    using B = xsimd::batch<double>;
    constexpr int W = static_cast<int>(B::size);
    constexpr double ewald_f = 1.1283791670955126; // 2/√π
    const B a(alpha), inv_a(1.0 / alpha);
    for (int k = 0; k < n; k += W) {
        const B rsq = B::load_unaligned(r2 + k);
        const B r = xsimd::sqrt(rsq);
        const B inv_r = B(1.0) / r;
        const B x = a * r;
        B erfc_x, exp_m;
        ewald_erfc_exp(x, inv_r * inv_a, erfc_x, exp_m);
        const B ev = erfc_x * inv_r;
        const B fv =
            (erfc_x + B(ewald_f) * x * exp_m) * (inv_r * inv_r * inv_r);
        ev.store_unaligned(e + k);
        fv.store_unaligned(f + k);
    }
}

/// @brief Lanes per batch of ewald_pair_factors (pad arrays to a multiple).
/// @return The xsimd double batch width of this build (count).
constexpr int ewald_batch_width() {
    return static_cast<int>(xsimd::batch<double>::size);
}

} // namespace md
} // namespace cpu
} // namespace ATV
