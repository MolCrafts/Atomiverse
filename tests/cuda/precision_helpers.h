#pragma once

#include <algorithm>
#include <limits>
#include <type_traits>

#include "atomiverse/cuda/frame/types.cuh"

namespace atv_test {

// scale is the absolute magnitude times the rounding-error amplification.
template <class Scalar>
constexpr double tolerance(double fp64, double scale) {
    static_assert(std::is_same_v<Scalar, float>
                  || std::is_same_v<Scalar, double>);
    if constexpr (std::is_same_v<Scalar, float>)
        return std::max(fp64, scale * std::numeric_limits<float>::epsilon());
    return fp64;
}

} // namespace atv_test
