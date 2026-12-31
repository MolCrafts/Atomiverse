#pragma once
#include <cmath>

namespace ATV::dispersion::internal
{
// Atomic units. Inputs are positive, validated by the molecular consumer.
struct TsAtom
{
    double alpha, c6, radius;
    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        TsAtom scaled(double v) const
    {
        return {alpha * v, c6 * v * v, radius * std::cbrt(v)};
    }

    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        constexpr double combine(TsAtom b) const
    {
        return 2 * c6 * b.c6 / (c6 * b.alpha / alpha + b.c6 * alpha / b.alpha);
    }
};

struct TsPair
{
    double free_c6, sr, d;
    struct Term
    {
        double energy, dr, dva, dvb;
    };
    // va and vb are volume ratios, ra and rb are already scaled radii.
    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Term evaluate(double r, double va, double vb, double ra, double rb) const
    {
        const double sum = ra + rb;
        const double t = r / (sr * sum);
        const double f = 1 / (1 + std::exp(d * (1 - t)));
        const double r3 = r * r * r;
        const double e = -free_c6 * va * vb * f / (r3 * r3);
        const double response = d * t * (1 - f);
        return {e, e * (response - 6) / r, e * (1 - response * ra / (3 * sum)) / va,
                e * (1 - response * rb / (3 * sum)) / vb};
    }
};
} // namespace ATV::dispersion::internal
