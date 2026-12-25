/// @file electronic/ityh_attenuation.h
/// @brief Large-argument ITYH short-range exchange attenuation.
#pragma once

namespace ATV::electronic::internal {

inline constexpr double kItyhSeriesStart = 1.35;

struct ItyhAttenuation {
    double value, scaled_derivative, g;
};

// A = q P(q), q = a^-2. Keep terms through a^-18 to resolve the derivative
// at the switch. The coefficient of q^n is 2(-1)^(n+1) / (4^n (n+2)! (2n+1)).
// Form G = A + a A'/2 directly because its leading q term cancels.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline ItyhAttenuation ityh_series(double a) {
    constexpr double coeff[] = {
        1. / 36,          -1. / 960,           1. / 26880,
        -1. / 829440,     1. / 28385280,       -1. / 1073479680,
        1. / 44590694400, -1. / 2021444812800, 1. / 99407521382400};
    const double q = 1 / (a * a);
    double p = coeff[8], dp = 0;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = 7; j >= 0; --j) {
        dp = p + q * dp;
        p = coeff[j] + q * p;
    }
    return {q * p, -2.0 * q * (p + q * dp), -q * q * dp};
}

} // namespace ATV::electronic::internal
