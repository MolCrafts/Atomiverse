/// @file electronic/ityh_attenuation.h
/// @brief Large-argument ITYH short-range exchange attenuation.
#pragma once

namespace ATV::electronic::internal
{

inline constexpr double kItyhSeriesStart = 1.0;

struct ItyhAttenuation
{
    double value, scaled_derivative, g;
};

// A = q P(q), q = a^-2. For q <= 1, the first omitted term in G is at
// most 11 q^12 / 18282612774666240000. This avoids cancellation
// in the FP64 closed form below the former switch at a = 1.35. The coefficient of q^n is 2(-1)^(n+1) / (4^n (n+2)! (2n+1)).
// Form G = A + a A'/2 directly because its leading q term cancels.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline ItyhAttenuation ityh_series(double a)
{
    constexpr double coeff[] = {1. / 36,
                                -1. / 960,
                                1. / 26880,
                                -1. / 829440,
                                1. / 28385280,
                                -1. / 1073479680,
                                1. / 44590694400,
                                -1. / 2021444812800,
                                1. / 99407521382400,
                                -1. / 5273830608076800,
                                1. / 300357209869516800};
    const double q = 1 / (a * a);
    double p = coeff[10];
    double dp = 0;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = 9; j >= 0; --j)
    {
        dp = p + q * dp;
        p = coeff[j] + q * p;
    }
    return {q * p, -2.0 * q * (p + q * dp), -q * q * dp};
}

} // namespace ATV::electronic::internal
