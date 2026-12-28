/// @file core/pair_kernel.h
/// @brief Backend-agnostic, potential-neutral pairwise force/energy kernels.
///
/// force-infra-03: the per-pair force *math* lives here, ONCE, decoupled from
/// the neighbor traversal/reduction (which stays per-backend — CPU SIMD
/// ket-loop, CUDA Verlet kernel). A `PairKernel` maps a squared distance (and
/// the pair's charges) to a `PairContribution` — the scalar `fpair` such that
/// the force on atom *i* is `fpair * (r_i - r_j)`, plus the pair potential
/// energy. LJ is just one instance; Coulomb real-space is a co-equal instance;
/// a combined style is `SumKernel<LJKernel, CoulKernel>` (one neighbor walk,
/// two contributions).
///
/// Every kernel is templated on the scalar type `T` so ONE definition
/// instantiates for `double` (CPU scalar tail), a SIMD batch (CPU ket-loop),
/// and the CUDA device real/work type. Each term masks its own cutoff
/// branch-free (multiply by a 0/1 `T`), so combined styles with different
/// LJ/Coulomb cutoffs compose correctly and vectorize.
///
/// Both backends include it from core: the CUDA cluster-tile engine (through
/// the tile terms of `cuda/potentials/pair_kernel.cuh`) and the CPU
/// `md::PairLoop` kernels (WCA uses `LJKernel` there).
///
/// The header is CUDA-safe: in a `.cu` translation unit only the scalar/device
/// math is compiled; the SIMD batch overloads are guarded out (a `.cu` only
/// ever instantiates the device scalar type).
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_PAIR_HD __host__ __device__
#else
#define ATV_PAIR_HD
#include <xsimd/xsimd.hpp>
#endif

namespace ATV::potentials
{

/// @brief One pair's contribution: `force_on_i = fpair * (r_i - r_j)`, `energy`.
template <class T>
struct PairContribution
{
    T fpair;
    T energy;
};

// ── Width-agnostic math helpers ──────────────────────────────────────────────
// Scalar overloads (host: std::; device: CUDA global namespace, selected by
// __CUDA_ARCH__). Batch overloads are added below, only in non-CUDA TUs.

ATV_PAIR_HD inline double av_sqrt(double x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}
ATV_PAIR_HD inline float av_sqrt(float x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::sqrtf(x);
#else
    return std::sqrt(x);
#endif
}
ATV_PAIR_HD inline double av_exp(double x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::exp(x);
#else
    return std::exp(x);
#endif
}
ATV_PAIR_HD inline float av_exp(float x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::expf(x);
#else
    return std::exp(x);
#endif
}
ATV_PAIR_HD inline double av_erfc(double x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::erfc(x);
#else
    return std::erfc(x);
#endif
}
ATV_PAIR_HD inline float av_erfc(float x)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::erfcf(x);
#else
    return std::erfc(x);
#endif
}

/// @brief erfc(x) for a caller that already holds exp(-x²): on the device
/// `erfcx(x)·exp(-x²)` reuses that exponential (erfc would evaluate its
/// own); on the host plain erfc.
ATV_PAIR_HD inline double av_erfc_exp(double x, double expm2)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::erfcx(x) * expm2;
#else
    (void)expm2;
    return std::erfc(x);
#endif
}
ATV_PAIR_HD inline float av_erfc_exp(float x, float expm2)
{
#if defined(ATV_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    // Evaluate the same polynomial with wider intermediates on AMD to
    // avoid losing several float ulps to cancellation near the origin.
    const double t = 1.0 / (1.0 + 0.3275911 * double(x));
    return static_cast<float>(
        t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) *
        double(expm2));
#elif defined(__CUDA_ARCH__)
    // Abramowitz & Stegun 7.1.26: |error| < 1.5e-7, the resolution of this
    // float path. erfcxf cost 9% of the tile kernel on an A100 (541,296 atoms).
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    return t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) *
           expm2;
#else
    (void)expm2;
    return std::erfc(x);
#endif
}

/// @brief Cutoff indicator as a 0/1 value of type `T`: 1 where `r2 < rc2`.
ATV_PAIR_HD inline double pair_inside(double r2, double rc2) { return r2 < rc2 ? 1.0 : 0.0; }
ATV_PAIR_HD inline float pair_inside(float r2, float rc2) { return r2 < rc2 ? 1.0f : 0.0f; }

#if !defined(__CUDACC__) && !defined(__HIPCC__)
// SIMD batch overloads (CPU only). erfc/exp/sqrt/select are batch primitives.
inline xsimd::batch<double> av_sqrt(xsimd::batch<double> x) { return xsimd::sqrt(x); }
inline xsimd::batch<double> av_exp(xsimd::batch<double> x) { return xsimd::exp(x); }
inline xsimd::batch<double> av_erfc(xsimd::batch<double> x) { return xsimd::erfc(x); }
inline xsimd::batch<double> av_erfc_exp(xsimd::batch<double> x, xsimd::batch<double> /*expm2*/)
{
    return xsimd::erfc(x);
}
inline xsimd::batch<double> pair_inside(xsimd::batch<double> r2, xsimd::batch<double> rc2)
{
    return xsimd::select(r2 < rc2, xsimd::batch<double>(1.0), xsimd::batch<double>(0.0));
}
#endif

// ── Kernels ──────────────────────────────────────────────────────────────────

namespace internal
{

// Unmasked radial laws. The traversal has already selected 0 < r² < rc².
struct YukawaKernel
{
    double amplitude, kappa, shift;

    YukawaKernel() = default;
    YukawaKernel(double A, double inverse_length, double cutoff) : amplitude(A), kappa(inverse_length)
    {
        if (!(cutoff > 0.0))
            throw std::invalid_argument("PairYukawa: cutoff must be > 0");
        if (!(kappa >= 0.0))
            throw std::invalid_argument("PairYukawa: kappa must be ≥ 0");
        shift = A * std::exp(-kappa * cutoff) / cutoff;
    }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2) const
    {
        const T r = av_sqrt(r2);
        const T kr = T(kappa) * r;
        const T inv_r = T(1) / r;
        const T b = T(amplitude) * av_exp(-kr) * inv_r;
        return {b * (kr + T(1)) * inv_r * inv_r, b - T(shift)};
    }
};

struct BuckKernel
{
    double amplitude, inv_rho, dispersion, shift;

    BuckKernel() = default;
    BuckKernel(double A, double rho, double C, double cutoff) : amplitude(A), dispersion(C)
    {
        if (!(cutoff > 0.0))
            throw std::invalid_argument("PairBuck: cutoff must be > 0");
        if (!(rho > 0.0))
            throw std::invalid_argument("PairBuck: rho must be > 0");
        if (!(A >= 0.0))
            throw std::invalid_argument("PairBuck: A must be ≥ 0");
        if (!(C >= 0.0))
            throw std::invalid_argument("PairBuck: C must be ≥ 0");
        inv_rho = 1 / rho;
        const double rc2 = cutoff * cutoff;
        shift = A * std::exp(-cutoff / rho) - C / (rc2 * rc2 * rc2);
    }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2) const
    {
        const T u = av_sqrt(r2) * T(inv_rho);
        const T b = T(amplitude) * av_exp(-u);
        const T inv_r2 = T(1) / r2;
        // Near force balance, cubing a rounded reciprocal amplifies
        // cancellation in b*u - 6*c, especially for FP32 tiles.
        const T c = T(dispersion) / (r2 * r2 * r2);
        return {(b * u - T(6) * c) * inv_r2, b - c - T(shift)};
    }
};

struct MorseKernel
{
    double depth, alpha, r0, shift;

    MorseKernel() = default;
    MorseKernel(double D, double inverse_width, double minimum, double cutoff)
        : depth(D), alpha(inverse_width), r0(minimum)
    {
        if (!(cutoff > 0.0))
            throw std::invalid_argument("PairMorse: cutoff must be > 0");
        const double xc = std::exp(-alpha * (cutoff - r0));
        shift = D * (1 - xc) * (1 - xc);
    }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2) const
    {
        const T r = av_sqrt(r2);
        const T x = av_exp(-T(alpha) * (r - T(r0)));
        const T delta = T(1) - x;
        return {-T(2) * T(depth) * T(alpha) * delta * x / r, T(depth) * delta * delta - T(shift)};
    }
};

struct LJSoftCoefficients
{
    double eps4, sigma6, shift, alpha_sigma6, power;

    LJSoftCoefficients(double epsilon, double sigma, double cutoff, double alpha, double p)
        : eps4(4 * epsilon), power(p)
    {
        if (!(epsilon > 0.0))
            throw std::invalid_argument("PairLJSoft: epsilon must be > 0");
        if (!(sigma > 0.0))
            throw std::invalid_argument("PairLJSoft: sigma must be > 0");
        if (!(cutoff > 0.0))
            throw std::invalid_argument("PairLJSoft: cutoff must be > 0");
        if (!(alpha > 0.0))
            throw std::invalid_argument("PairLJSoft: alpha must be > 0");
        if (!(p > 0.0))
            throw std::invalid_argument("PairLJSoft: p must be > 0");
        sigma6 = sigma * sigma * sigma * sigma * sigma * sigma;
        alpha_sigma6 = alpha * sigma6;
        const double inv = 1 / (cutoff * cutoff);
        const double t = inv * inv * inv * sigma6;
        shift = eps4 * (t * t - t);
    }
};

struct CoulSoftCoefficients
{
    double inv_rc, alpha_sigma6, power;

    CoulSoftCoefficients(double cutoff, double sigma_c, double alpha, double p) : power(p)
    {
        if (!(cutoff > 0.0))
            throw std::invalid_argument("PairCoulSoft: cutoff must be > 0");
        if (!(sigma_c > 0.0))
            throw std::invalid_argument("PairCoulSoft: sigma_c must be > 0");
        if (!(alpha > 0.0))
            throw std::invalid_argument("PairCoulSoft: alpha must be > 0");
        if (!(p > 0.0))
            throw std::invalid_argument("PairCoulSoft: p must be > 0");
        const double sigma6 = sigma_c * sigma_c * sigma_c * sigma_c * sigma_c * sigma_c;
        alpha_sigma6 = alpha * sigma6;
        inv_rc = 1 / cutoff;
    }
};

/// @brief Check the coupling of a soft-core pair.
/// @param who Class name for the message.
/// @param lambda Dimensionless coupling.
/// @param power Soft-core power p: below 1 the derivative diverges at lambda = 1.
/// @return lambda.
/// @throws std::invalid_argument outside [0, 1], and at 1 when `power < 1`.
inline double checked_coupling(const char* who, double lambda, double power)
{
    if (!(lambda >= 0 && lambda <= 1))
        throw std::invalid_argument(std::string(who) + ": lambda must be in [0, 1]");
    if (lambda == 1 && power < 1)
        throw std::invalid_argument(std::string(who) + ": lambda = 1 needs p >= 1 for a finite derivative");
    return lambda;
}

template <class T>
struct SoftContribution
{
    T fpair, energy, derivative;
};

// One-leg Beutler map. Prepare the lambda-dependent terms outside the walk.
// Both legs shift by the hard potential at rc, independent of lambda.
struct BeutlerKernel
{
    double lambda, offset, slope;

    BeutlerKernel(double coupling, double alpha_sigma6, double p)
        : lambda(std::clamp(coupling, 0.0, 1.0)), offset(alpha_sigma6 * std::pow(1 - lambda, p)),
          slope(p == 1 ? -alpha_sigma6 : -alpha_sigma6 * p * std::pow(1 - lambda, p - 1))
    {
    }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] SoftContribution<T> lj(T r2, T sigma6, T eps4, T shift) const
    {
        const T r4 = r2 * r2;
        const T inv_s = T(1) / (r4 * r2 + T(offset));
        const T t = sigma6 * inv_s;
        const T v = eps4 * (t * t - t) - shift;
        return apply(r4, v, eps4 * (t - T(2) * t * t) * inv_s);
    }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] SoftContribution<T> coulomb(T r2, T qq, T inv_rc) const
    {
        const T r4 = r2 * r2;
        const T s = r4 * r2 + T(offset);
        const T g = qq * std::pow(s, -T(1) / T(6));
        return apply(r4, g - qq * inv_rc, -g / (T(6) * s));
    }

  private:
    // S = r^6 + offset. Differentiate lambda * v(S) in both variables.
    template <class T>
    ATV_PAIR_HD [[nodiscard]] SoftContribution<T> apply(T r4, T v, T dv_ds) const
    {
        const T scaled = T(lambda) * dv_ds;
        return {-T(6) * r4 * scaled, T(lambda) * v, v + scaled * T(slope)};
    }
};

} // namespace internal

/// @brief Lennard-Jones 12-6 with shifted potential. Parameters held as
/// `double`; the math runs in `T`. Single-type; per-type tables can layer on
/// later without changing the seam.
struct LJKernel
{
    double eps = 0.0;
    double sigma_sq = 0.0;
    double cutoff_sq = 0.0;
    double v_shift = 0.0;

    /// LJ is charge-independent — lets the launcher skip per-pair charge reads.
    static constexpr bool needs_charge = false;

    /// Outer cutoff² for the launcher's pre-skip.
    ATV_PAIR_HD [[nodiscard]] double cutoff() const { return cutoff_sq; }

    /// Unmasked evaluation — the caller (single-kernel launcher) guarantees
    /// `r2 < cutoff()`, so no per-pair mask is computed (perf-parity with the
    /// hand-written kernel).
    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2, T /*qi*/, T /*qj*/) const
    {
        const T inv_r2 = T(1.0) / r2;
        const T sr2 = T(sigma_sq) * inv_r2;
        const T sr6 = sr2 * sr2 * sr2;
        const T sr12 = sr6 * sr6;
        // Round the FP64 force polynomial once, as in the CPU LJ walk.
        // Sharing the rounded energy product loses the residual when
        // another interaction cancels this force at a stationary point.
        T radial;
        if constexpr (std::is_same_v<T, double>)
        {
            radial = std::fma(2.0 * sr6, sr6, -sr6);
        }
        else
        {
            radial = T(2.0) * sr12 - sr6;
        }
        const T fpair = T(24.0) * T(eps) * radial * inv_r2;
        const T energy = T(4.0) * T(eps) * (sr12 - sr6) - T(v_shift);
        return {fpair, energy};
    }

    /// Masked evaluation — zeroes the contribution beyond the LJ cutoff. Used
    /// when composed (SumKernel) where `r2` may exceed this term's cutoff.
    template <class T>
    ATV_PAIR_HD PairContribution<T> operator()(T r2, T qi, T qj) const
    {
        const PairContribution<T> c = raw(r2, qi, qj);
        const T inside = pair_inside(r2, T(cutoff_sq));
        return {c.fpair * inside, c.energy * inside};
    }
};

/// @brief Real-space (screened) Coulomb — the short-range half of Ewald,
/// `E = qqr2e·q_i q_j·erfc(α r)/r`. Mirrors `cpu::CoulLong` exactly. `qqr2e` is
/// the Coulomb constant in the active unit system (qqrd2e).
struct CoulKernel
{
    double qqr2e = 0.0;
    double alpha = 0.0;
    double cutoff_sq = 0.0;
    static constexpr double kEwaldF = 1.1283791670955126; // 2/sqrt(pi)

    static constexpr bool needs_charge = true;

    ATV_PAIR_HD [[nodiscard]] double cutoff() const { return cutoff_sq; }

    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2, T qi, T qj, T excluded = static_cast<T>(0)) const
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        // One reciprocal square root instead of a square root and two
        // divisions; a combined tile term shares it with its LJ part.
        const T inv_r = ::rsqrt(r2);
        const T inv_r2 = inv_r * inv_r;
        const T r = r2 * inv_r;
        const T qq = T(qqr2e) * qi * qj * inv_r;
#else
        const T inv_r2 = T(1.0) / r2;
        const T r = av_sqrt(r2);
        const T qq = T(qqr2e) * qi * qj / r;
#endif
        const T grij = T(alpha) * r;
        const T expm2 = av_exp(-grij * grij);
        const T erfcv = av_erfc_exp(grij, expm2) - excluded;
        const T prefactor = qq;
        const T forcecoul = prefactor * (erfcv + T(kEwaldF) * grij * expm2);
        return {forcecoul * inv_r2, prefactor * erfcv};
    }

    template <class T>
    ATV_PAIR_HD PairContribution<T> operator()(T r2, T qi, T qj) const
    {
        const PairContribution<T> c = raw(r2, qi, qj);
        const T inside = pair_inside(r2, T(cutoff_sq));
        return {c.fpair * inside, c.energy * inside};
    }
};

/// @brief Compose two kernels into one neighbor-walk (e.g. lj/cut/coul/long):
/// sums their `fpair` and `energy` contributions per pair.
template <class A, class B>
struct SumKernel
{
    A a;
    B b;
    static constexpr bool needs_charge = A::needs_charge || B::needs_charge;

    /// Outer cutoff² = the larger of the two terms' cutoffs (the launcher
    /// pre-skips beyond it; each term still masks its own cutoff internally).
    ATV_PAIR_HD [[nodiscard]] double cutoff() const
    {
        const double ca = a.cutoff();
        const double cb = b.cutoff();
        return ca > cb ? ca : cb;
    }

    /// Within the outer cutoff a pair may still exceed one term's cutoff, so
    /// raw() sums the per-term MASKED contributions (a()/b()).
    template <class T>
    ATV_PAIR_HD [[nodiscard]] PairContribution<T> raw(T r2, T qi, T qj) const
    {
        const PairContribution<T> ca = a(r2, qi, qj);
        const PairContribution<T> cb = b(r2, qi, qj);
        return {ca.fpair + cb.fpair, ca.energy + cb.energy};
    }
    template <class T>
    ATV_PAIR_HD PairContribution<T> operator()(T r2, T qi, T qj) const
    {
        return raw(r2, qi, qj);
    }
};

} // namespace ATV::potentials
