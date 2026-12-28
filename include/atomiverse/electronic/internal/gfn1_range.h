#pragma once

namespace ATV::electronic::internal {
// xtb 6.8.0 scf_module.F90, accuracy 0.0001. Distances in Bohr.
inline constexpr double kShortRangeBohr = 25.;
inline constexpr double kPairRangeBohr = 50.;
inline constexpr double kSwitchWidthBohr = 0.05;

// The Gaussian exponent threshold is dimensionless.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool screen_primitive(double alpha, double beta, double r2) {
    return alpha * beta * r2 > 25. * (alpha + beta);
}
} // namespace ATV::electronic::internal
