#pragma once

namespace ATV::electronic::internal
{
// Pair ranges at SCC accuracy 0.0001. Distances in Bohr.
inline constexpr double kPrimitiveExponent = 25.;
inline constexpr double kShortRangeBohr = 25.;
inline constexpr double kPairRangeBohr = 50.;
inline constexpr double kSwitchWidthBohr = 0.05;

// The Gaussian exponent threshold is dimensionless.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline bool screen_primitive(double alpha, double beta, double r2, double limit = kPrimitiveExponent)
{
    return alpha * beta * r2 > limit * (alpha + beta);
}
} // namespace ATV::electronic::internal
