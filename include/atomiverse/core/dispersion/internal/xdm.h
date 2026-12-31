#pragma once
#include <cmath>
#include <numbers>

#include "atomiverse/core/unit_constants.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_XDM_HD __host__ __device__
#else
#define ATV_XDM_HD
#endif

namespace ATV::dispersion::internal
{
// Becke & Roussel, Phys Rev A 39, 3761 (1989). Solve the reciprocal
// equation (1 - 2/x) exp(2x/3) = y. Its derivative is positive on x>0,
// and the removable singularity at zero curvature becomes y=0.
ATV_XDM_HD inline double hole_root(double y)
{
    if (y == 0)
        return 2;
    double lo = y < 0 ? 0 : 2;
    double hi = y < 0 ? 2 : 4 + 1.5 * log1p(y);
    double x = y < 0 ? 2 / (1 - y) : 2 + 1.5 * log1p(y);
    for (int i = 0; i < 80; ++i)
    {
        const double e = exp(2 * x / 3);
        const double f = (1 - 2 / x) * e - y;
        if (fabs(f) <= 2e-14 * (1 + fabs(y)))
            return x;
        if (f < 0)
        {
            lo = x;
        }
        else
        {
            hi = x;
        }
        const double next = x - f / (e * (2 / (x * x) + (2.0 / 3) * (1 - 2 / x)));
        x = next > lo && next < hi ? next : (lo + hi) * 0.5;
    }
    return NAN;
}

ATV_XDM_HD inline double hole(double rho, double curvature)
{
    if (rho <= 1e-10)
        return 0;
    const double u = cbrt(std::numbers::pi * rho);
    const double x = hole_root(1.5 * curvature / (rho * u * u));
    return x * exp(-x / 3) / (2 * u);
}

template <class Atom>
ATV_XDM_HD inline void accumulate(Atom& m, double w, double r, double b)
{
    const double t = r > b ? r - b : 0;
    const double d1 = r - t;
    const double d2 = r * r - t * t;
    const double d3 = r * r * r - t * t * t;
    m.m1 += w * d1 * d1;
    m.m2 += w * d2 * d2;
    m.m3 += w * d3 * d3;
    m.volume += w * r * r * r;
    m.population += w;
}

template <class Pair, class Atom>
ATV_XDM_HD inline Pair xdm_pair(const Atom& a, const Atom& b, double a1, double a2)
{
    const double t = a.alpha * b.alpha / (a.m1 * b.alpha + b.m1 * a.alpha);
    const double c6 = t * a.m1 * b.m1;
    const double c8 = 1.5 * t * (a.m1 * b.m2 + a.m2 * b.m1);
    const double c10 = t * (2 * (a.m1 * b.m3 + a.m3 * b.m1) + 4.2 * a.m2 * b.m2);
    const double rc = (sqrt(c8 / c6) + sqrt(c10 / c8) + sqrt(sqrt(c10 / c6))) / 3;
    return {c6, c8, c10, a1 * rc + a2 * units::kAngstromInBohr};
}

struct PairContribution
{
    double energy;
    double force; // Multiply by the displacement from i to j for the force on i.
};

template <class Pair>
ATV_XDM_HD inline PairContribution damped_pair(const Pair& p, double r2)
{
    const double d2 = p.radius * p.radius;
    const double cn[] = {p.c6, p.c8, p.c10};
    double rn = r2 * r2;
    double dn = d2 * d2;
    PairContribution result{};
    for (int k = 0; k < 3; ++k)
    {
        const double denom = rn * r2 + dn * d2;
        result.energy -= cn[k] / denom;
        result.force += (6 + 2 * k) * cn[k] * rn / (denom * denom);
        rn *= r2;
        dn *= d2;
    }
    return result;
}
} // namespace ATV::dispersion::internal

#undef ATV_XDM_HD
