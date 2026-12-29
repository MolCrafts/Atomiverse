/// @file cuda/frame/force_codec.h
/// @brief CUDA-free host and device arithmetic for the force columns.
#pragma once

#include <climits>
#include <cmath>

#include "atomiverse/cuda/frame/types.cuh"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_FORCE_HD __host__ __device__ __forceinline__
#else
#define ATV_FORCE_HD inline
#endif

namespace ATV::cuda
{

/// @brief kJ/mol/nm per eV/Angstrom (CODATA 2018 eV in kJ/mol, times 10).
inline constexpr double kKjPerMolNmPerEvPerAngstrom = 964.8533212331002;

/// @brief Fixed-point force scale [1 / (eV/Angstrom)]: 2^32 per kJ/mol/nm
///        expressed in ATV force units.
inline constexpr double kForceFixedScale = 4294967296.0 * kKjPerMolNmPerEvPerAngstrom;

/// @brief Inverse fixed-point force scale [eV/Angstrom].
inline constexpr double kForceFixedResolution = 1.0 / kForceFixedScale;

/// @brief Exclusive bound of a scaled contribution: 2^63.
inline constexpr double kFixedLimit = 9223372036854775808.0;

/// @brief Residual ticks per coarse tick in FP64.
/// Half a tick is below 3.5e-27, resolving 6e-18 forces to 1e-9.
/// Two opposing deposits lose at most one tick (< 1e-25) in total.
/// A signed limb holds at least 262144 same-sign sub-tick deposits.
/// Carry whole ticks before accumulation so each residual is sub-tick.
inline constexpr long long kResidualScale = 1LL << 45;

namespace force_codec
{
/// @brief Storage representations supported by the force columns.
template <typename Word>
concept Storage = std::is_same_v<Word, ForceWords> || std::is_same_v<Word, long long>;

/// @brief Add modulo 2^64 without signed overflow, reporting signed wrap.
ATV_FORCE_HD bool sum_word(long long a, long long b, long long& result)
{
    using U = unsigned long long;
    const U sum = static_cast<U>(a) + static_cast<U>(b);
    result = static_cast<long long>(sum);
    return (((static_cast<U>(a) ^ sum) & (static_cast<U>(b) ^ sum)) >> 63) == 0;
}
} // namespace force_codec

/// @brief Encode a force in run units, rejecting nonfinite and out-of-range values.
/// @param value Force contribution.
/// @param encoded Receives the fixed-point representation on success.
/// @return Whether the contribution fits the original coarse range.
template <typename T, force_codec::Storage Word>
ATV_FORCE_HD bool encode_force(T value, Word& encoded)
{
    // Use double scaling even for an explicitly float input in a double build.
    // Otherwise a large FP32 product can miss by billions of coarse ticks.
    using Scale = std::conditional_t<std::is_same_v<Word, ForceWords>, double, T>;
    const Scale scaled = Scale(value) * Scale(kForceFixedScale);
    if (!(scaled < Scale(kFixedLimit) && scaled > -Scale(kFixedLimit)))
        return false;
    const auto coarse = static_cast<long long>(scaled);
    if constexpr (std::is_same_v<Word, ForceWords>)
    {
        const double remainder = ::fma(static_cast<double>(value), kForceFixedScale, -static_cast<double>(coarse));
        // Near the limit the product can round by 512 coarse ticks.
        // Split after rounding so even a carry from the last bit is included.
        const auto ticks = ::llrint(remainder * kResidualScale);
        encoded.residual = ticks % kResidualScale;
        return force_codec::sum_word(coarse, ticks / kResidualScale, encoded.coarse) && encoded.coarse != LLONG_MIN;
    }
    else
    {
        encoded = coarse;
    }
    return true;
}

namespace force_codec
{
/// @brief Combine coarse and residual words before conversion to force units.
ATV_FORCE_HD double ticks(ForceWords encoded)
{
    const auto carry = encoded.residual / kResidualScale;
    const auto fraction = encoded.residual % kResidualScale;
    // A faulted column can be visited before the host observes the fault.
    const auto whole = static_cast<long long>(static_cast<unsigned long long>(encoded.coarse) + carry);
    return static_cast<double>(whole) + static_cast<double>(fraction) / kResidualScale;
}
} // namespace force_codec

/// @brief Decode a fixed-point force after integer cancellation.
/// @tparam DivideByScale Divide ticks by the original FP64 scale before
/// rounding to T. This preserves a two-word unit force exactly and avoids
/// rounding single-word ticks to float before conversion. The default
/// multiplies by the rounded reciprocal.
/// @param encoded Accumulated force words.
/// @return Force in run units.
template <typename T, bool DivideByScale = false, force_codec::Storage Word>
ATV_FORCE_HD T decode_force(Word encoded)
{
    if constexpr (std::is_same_v<Word, ForceWords>)
    {
        if constexpr (DivideByScale)
            return T(force_codec::ticks(encoded) / kForceFixedScale);
        return T(force_codec::ticks(encoded) * kForceFixedResolution);
    }
    else
    {
        if constexpr (DivideByScale)
            return T(double(encoded) / kForceFixedScale);
        return T(encoded) * T(kForceFixedResolution);
    }
}

namespace force_codec
{
/// @brief Check the exclusive physical limit after carrying whole residual ticks.
ATV_FORCE_HD bool in_force_range(ForceWords sum)
{
    long long whole = 0;
    return sum_word(sum.coarse, sum.residual / kResidualScale, whole) &&
           (whole != LLONG_MIN || sum.residual % kResidualScale > 0);
}

/// @brief Add encoded words, checking each limb and the normalized result.
ATV_FORCE_HD bool sum_fixed(ForceWords a, ForceWords b, ForceWords& result)
{
    const bool coarse = sum_word(a.coarse, b.coarse, result.coarse);
    const bool residual = sum_word(a.residual, b.residual, result.residual);
    return coarse && residual && in_force_range(result);
}

ATV_FORCE_HD bool sum_fixed(long long a, long long b, long long& result)
{
    return sum_word(a, b, result) && result != LLONG_MIN;
}
} // namespace force_codec
} // namespace ATV::cuda

#undef ATV_FORCE_HD
