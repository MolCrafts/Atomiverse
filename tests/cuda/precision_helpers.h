/// @file tests/cuda/precision_helpers.h
/// @brief Precision-aware test tolerances shared by the CUDA unit tests.
#pragma once

#include <algorithm>
#include <limits>
#include <type_traits>

namespace atv_test {

/// @brief Tolerance of a check whose operands are stored as `Scalar`.
/// @param fp64 The bound in FP64; returned unchanged when `Scalar` is double.
/// @param scale The absolute magnitude times the rounding-error
///        amplification, derived at each use.
/// @return `fp64` for double, `max(fp64, scale * eps_f32)` for float.
template <class Scalar>
constexpr double tolerance(double fp64, double scale) {
    static_assert(std::is_same_v<Scalar, float>
                  || std::is_same_v<Scalar, double>);
    if constexpr (std::is_same_v<Scalar, float>)
        return std::max(fp64, scale * std::numeric_limits<float>::epsilon());
    return fp64;
}

} // namespace atv_test
