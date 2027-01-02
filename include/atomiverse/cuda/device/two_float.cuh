/// @file cuda/device/two_float.cuh
/// @brief A number as the unevaluated sum of two FP32 values, about 48 bits.
///
/// The additions and products recover their rounding errors exactly
/// (T. J. Dekker, Numer. Math. 18, 224 (1971); D. E. Knuth, The Art of
/// Computer Programming, vol. 2, sec. 4.2.2). Every result has an error of a
/// few 2^-48 relative to its operands, which is the resolution of a stored
/// coordinate pair (`pos_t` primary and correction). Many devices run FP64 at
/// 1/32 or 1/64 of the FP32 rate. There this arithmetic is several times
/// faster, see `is_faster`.
///
/// The error terms are exact only if no product is fused into an addition and
/// no operation is reordered, so every FP32 operation names its rounding.
/// The range is that of FP32: callers check their input with
/// `fits` and keep an FP64 path for everything else.
#pragma once

#include "atomiverse/cuda/device/error.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

/// Everything lives in one namespace of its own and is found through the
/// argument: a `sqrt` in `ATV::cuda` would hide the one of the language.
namespace ATV::cuda::two_float
{
// One correctly rounded FP32 operation each.
__device__ __forceinline__ float add(float a, float b)
{
#ifdef ATV_GPU_HIP
#pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

__device__ __forceinline__ float mul(float a, float b)
{
#ifdef ATV_GPU_HIP
#pragma clang fp contract(off)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

__device__ __forceinline__ float fused(float a, float b, float c)
{
#ifdef ATV_GPU_HIP
    return __builtin_fmaf(a, b, c);
#else
    return __fmaf_rn(a, b, c);
#endif
}

/// @brief The FP32 value as FP64, by its bits. A conversion instruction
///        runs on the slow FP64 units. Subnormal values become zero.
__device__ __forceinline__ double widen(float value)
{
    const unsigned bits = __float_as_uint(value);
    const unsigned magnitude = bits & 0x7fffffffU;
    // The exponent bias grows by 1023 - 127. Infinity and NaN need the
    // largest exponent of the wider format.
    const unsigned bias = magnitude < 0x7f800000U ? 0x38000000U : 0x70000000U;
    const unsigned high = magnitude < 0x00800000U ? 0U : (magnitude >> 3) + bias;
    const unsigned low = magnitude < 0x00800000U ? 0U : bits << 29;
    return __hiloint2double(static_cast<int>(high | (bits & 0x80000000U)), static_cast<int>(low));
}

/// @brief The sum hi + lo with |lo| at most half a unit in the last place of hi.
struct alignas(8) TwoFloat
{
    float hi, lo;

    TwoFloat() = default;
    __host__ __device__ __forceinline__ constexpr TwoFloat(float value) : hi(value), lo(0) {}
    __host__ __device__ __forceinline__ constexpr TwoFloat(float high, float low) : hi(high), lo(low) {}
    __host__ __device__ __forceinline__ constexpr explicit TwoFloat(int value) : TwoFloat(static_cast<float>(value)) {}

    /// @brief Split an FP64 value. The device does it by the bits, for the
    ///        same reason as `widen`.
    __host__ __device__ __forceinline__ explicit TwoFloat(double value)
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const auto high = static_cast<unsigned>(__double2hiint(value));
        const auto low = static_cast<unsigned>(__double2loint(value));
        const unsigned sign = high & 0x80000000U;
        const unsigned magnitude = high & 0x7fffffffU;
        // Below the FP32 range: zero. Above it: infinity or NaN.
        if (magnitude < 0x38100000U)
        {
            hi = __uint_as_float(sign);
            lo = 0;
            return;
        }
        if (magnitude >= 0x47f00000U)
        {
            const bool nan = magnitude > 0x7ff00000U || (magnitude == 0x7ff00000U && low != 0);
            hi = __uint_as_float(sign | 0x7f800000U | (nan ? 0x400000U : 0U));
            lo = 0;
            return;
        }
        // The leading 24 bits, cut off, and the other 29 bits as an integer.
        const float head = __uint_as_float(sign | (((magnitude - 0x38000000U) << 3) | (low >> 29)));
        const unsigned exponent = magnitude >> 20;
        // Unit of the integer: 2^(exponent - 1075), zero below the FP32 range.
        const float unit = exponent < 949U ? 0.F : __uint_as_float(sign | ((exponent - 948U) << 23));
        const float tail = mul(static_cast<float>(low & 0x1fffffffU), unit);
        hi = add(head, tail);
        lo = add(tail, -add(hi, -head));
#else
        hi = static_cast<float>(value);
        lo = static_cast<float>(value - static_cast<double>(hi));
#endif
    }

    __host__ __device__ __forceinline__ explicit operator double() const
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return widen(hi) + widen(lo);
#else
        return static_cast<double>(hi) + static_cast<double>(lo);
#endif
    }
    __host__ __device__ __forceinline__ explicit operator float() const { return hi; }
};

/// @brief a + b and its rounding error, for |a| >= |b| or a = 0.
__device__ __forceinline__ TwoFloat quick_sum(float a, float b)
{
    const float sum = add(a, b);
    return {sum, add(b, -add(sum, -a))};
}

/// @brief a + b and its rounding error.
__device__ __forceinline__ TwoFloat exact_sum(float a, float b)
{
    const float sum = add(a, b);
    const float part = add(sum, -a);
    return {sum, add(add(a, -add(sum, -part)), add(b, -part))};
}

/// @brief a b, not normalized: lo collects every smaller term.
__device__ __forceinline__ TwoFloat raw_product(TwoFloat a, TwoFloat b)
{
    const float product = mul(a.hi, b.hi);
    return {product, fused(a.lo, b.hi, fused(a.hi, b.lo, fused(a.hi, b.hi, -product)))};
}

__device__ __forceinline__ TwoFloat raw_product(TwoFloat a, float b)
{
    const float product = mul(a.hi, b);
    return {product, fused(a.lo, b, fused(a.hi, b, -product))};
}

/// @brief a + b of two numbers that need not be normalized.
__device__ __forceinline__ TwoFloat sum(TwoFloat a, TwoFloat b)
{
    const TwoFloat high = exact_sum(a.hi, b.hi);
    return quick_sum(high.hi, add(high.lo, add(a.lo, b.lo)));
}

/// @brief a - b with an error relative to the result, also where nearly
///        equal numbers cancel: for two stored coordinates.
__device__ __forceinline__ TwoFloat difference(TwoFloat a, TwoFloat b)
{
    const TwoFloat high = exact_sum(a.hi, -b.hi);
    const TwoFloat low = exact_sum(a.lo, -b.lo);
    const TwoFloat sum = quick_sum(high.hi, add(high.lo, low.hi));
    return quick_sum(sum.hi, add(sum.lo, low.lo));
}
__device__ __forceinline__ TwoFloat operator-(TwoFloat a) { return {-a.hi, -a.lo}; }
__device__ __forceinline__ TwoFloat operator+(TwoFloat a, TwoFloat b) { return sum(a, b); }
__device__ __forceinline__ TwoFloat operator-(TwoFloat a, TwoFloat b) { return sum(a, -b); }
__device__ __forceinline__ TwoFloat& operator-=(TwoFloat& a, TwoFloat b) { return a = a - b; }
__device__ __forceinline__ TwoFloat& operator+=(TwoFloat& a, TwoFloat b) { return a = a + b; }

__device__ __forceinline__ TwoFloat operator*(TwoFloat a, TwoFloat b)
{
    const TwoFloat product = raw_product(a, b);
    return quick_sum(product.hi, product.lo);
}

__device__ __forceinline__ TwoFloat operator*(TwoFloat a, float b)
{
    const TwoFloat product = raw_product(a, b);
    return quick_sum(product.hi, product.lo);
}

__device__ __forceinline__ TwoFloat operator*(float a, TwoFloat b) { return b * a; }

__device__ __forceinline__ bool operator<(TwoFloat a, TwoFloat b)
{
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}
__device__ __forceinline__ bool operator>(TwoFloat a, TwoFloat b) { return b < a; }

/// @brief a b + c with one normalization.
__device__ __forceinline__ TwoFloat fma(TwoFloat a, TwoFloat b, TwoFloat c) { return sum(c, raw_product(a, b)); }

/// @brief a b - c d.
__device__ __forceinline__ TwoFloat difference_of_products(TwoFloat a, TwoFloat b, TwoFloat c, TwoFloat d)
{
    return sum(raw_product(a, b), -raw_product(c, d));
}

/// @brief 1 / a in the builtin types.
template <class Real>
__device__ __forceinline__ Real reciprocal(Real a)
{
    return static_cast<Real>(1) / a;
}

/// @brief 1 / a: an FP32 estimate and the series in its residual.
__device__ __forceinline__ TwoFloat reciprocal(TwoFloat a)
{
#ifdef ATV_GPU_HIP
    const float estimate = 1.F / a.hi;
#else
    const float estimate = __fdividef(1.F, a.hi);
#endif
    const float error = fused(-a.lo, estimate, fused(-a.hi, estimate, 1.F));
    return quick_sum(estimate, mul(estimate, fused(error, error, error)));
}

__device__ __forceinline__ TwoFloat operator/(TwoFloat a, TwoFloat b) { return a * reciprocal(b); }

/// @brief 1 / sqrt(a) in the builtin types.
template <class Real>
__device__ __forceinline__ Real inverse_sqrt(Real a)
{
    return static_cast<Real>(1) / ::sqrt(a);
}

/// @brief 1 / sqrt(a) for a > 0, like `reciprocal`.
__device__ __forceinline__ TwoFloat inverse_sqrt(TwoFloat a)
{
    const float estimate = rsqrtf(a.hi);
    const float square = mul(estimate, estimate);
    const float remainder = fused(estimate, estimate, -square);
    float error = fused(-a.hi, square, 1.F);
    error = fused(-a.hi, remainder, fused(-a.lo, square, error));
    const float factor = mul(error, fused(0.375F, error, 0.5F));
    return quick_sum(estimate, mul(estimate, factor));
}

/// @brief sqrt(a), zero for a = 0 and NaN for a < 0.
__device__ __forceinline__ TwoFloat sqrt(TwoFloat a) { return a.hi == 0 ? TwoFloat{0.F} : a * inverse_sqrt(a); }

__device__ __forceinline__ TwoFloat fabs(TwoFloat a) { return a.hi < 0 ? -a : a; }

/// @brief Nearest whole number, for |a| < 2^22. At a tie, where lo decides,
///        the choice is arbitrary: both neighbors are equally far to 2^-24.
__device__ __forceinline__ float nearbyint(TwoFloat a) { return nearbyintf(a.hi); }

/// @brief Largest whole number that is not above a, for |a| < 2^24.
__device__ __forceinline__ float floor(TwoFloat a)
{
    const float whole = floorf(a.hi);
    return whole == a.hi && a.lo < 0 ? add(whole, -1.F) : whole;
}

/// @brief Is the value inside the range that kernels in two-float
///        arithmetic expect of masses, lengths and velocities?
///
/// A product of five such numbers or of their inverses lies between 2^-75
/// and 2^75. Its remainder, 2^-48 times smaller, is still a normal FP32
/// number, so no error term is lost.
inline bool fits(double value)
{
    const double magnitude = std::fabs(value);
    return magnitude >= 0x1p-15 && magnitude <= 0x1p15;
}

/// @brief Whether devices of this platform report their FP64 rate. HIP has
///        no value for it, and asking is an error there.
#ifdef ATV_GPU_HIP
inline constexpr bool kRateIsReported = false;
#else
inline constexpr bool kRateIsReported = true;
#endif

/// @brief Does the current device finish a kernel sooner in two-float
///        arithmetic than in FP64?
///
/// The device reports how many FP32 operations it does in the time of one
/// FP64 operation. A sum and a product take 11 and 7 FP32 operations here,
/// against two FP64 operations. Where the rate is not reported, FP64 stays.
inline bool is_faster()
{
#ifdef ATV_GPU_HIP
    return false;
#else
    int device = 0;
    int ratio = 0;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device));
    return 2 * ratio > 11 + 7;
#endif
}

/// @brief Three components in either number type.
template <class Real>
struct Vector3
{
    Real x, y, z;
};

template <class Real>
__device__ __forceinline__ Real dot(const Vector3<Real>& a, const Vector3<Real>& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ TwoFloat dot(const Vector3<TwoFloat>& a, const Vector3<TwoFloat>& b)
{
    const TwoFloat x = raw_product(a.x, b.x);
    const TwoFloat y = raw_product(a.y, b.y);
    const TwoFloat z = raw_product(a.z, b.z);
    const TwoFloat first = exact_sum(x.hi, y.hi);
    const TwoFloat second = exact_sum(first.hi, z.hi);
    const float rest = add(add(x.lo, y.lo), z.lo);
    return quick_sum(second.hi, add(add(first.lo, second.lo), rest));
}

template <class Real>
__device__ __forceinline__ Vector3<Real> cross(const Vector3<Real>& a, const Vector3<Real>& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

__device__ __forceinline__ Vector3<TwoFloat> cross(const Vector3<TwoFloat>& a, const Vector3<TwoFloat>& b)
{
    return {difference_of_products(a.y, b.z, a.z, b.y), difference_of_products(a.z, b.x, a.x, b.z),
            difference_of_products(a.x, b.y, a.y, b.x)};
}

} // namespace ATV::cuda::two_float

namespace ATV::cuda
{
using two_float::TwoFloat;
using two_float::Vector3;
} // namespace ATV::cuda
