#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ATV::potentials::internal
{
inline void validate_pim(const auto& pim)
{
    if (!std::isfinite(pim.cutoff) || pim.cutoff <= 0)
        throw std::invalid_argument("PimInducedDipole: cutoff must be finite and > 0");
    if (!std::isfinite(pim.thole_a) || pim.thole_a < 0)
        throw std::invalid_argument("PimInducedDipole: thole_a must be finite and >= 0");
    if (!std::isfinite(pim.tt_b) || pim.tt_b < 0)
        throw std::invalid_argument("PimInducedDipole: tt_b must be finite and >= 0");
    if (!std::isfinite(pim.pol_tol) || pim.pol_tol <= 0 || pim.pol_max_iter < 1)
        throw std::invalid_argument("PimInducedDipole: invalid SCC params");
    for (double a : pim.alpha_by_type)
    {
        if (!std::isfinite(a) || a < 0)
        {
            throw std::invalid_argument("PimInducedDipole: alpha_by_type "
                                        "entries must be finite and >= 0");
        }
    }
}

struct PimSite
{
    double alpha, inv_root;
};

// Unlisted types and padding lanes have no induced moment.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PimSite pim_site(int type, const double* types, std::size_t count)
{
    if (type < 0 || static_cast<std::size_t>(type) >= count)
        return {0, 0};
    const double alpha = types[type];
    return {alpha, alpha > 0 ? 1 / std::sqrt(alpha) : 0};
}

// λ3 and λ5 multiply the permanent and induced fields. The force
// also needs λ7 and the radial derivatives of the TT factors.
struct PimDamping
{
    double l3 = 1, l5 = 1, l7 = 1;
    double f3 = 1, f5 = 1, df3 = 0, df5 = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PimDamping pim_damping(double r, double scale, double tt_b)
{
    PimDamping d;
    if (scale > 0)
    {
        const double t = scale * r * r * r;
        const double e = std::exp(-t);
        d.l3 = 1 - e;
        d.l5 = d.l3 - t * e;
        d.l7 = d.l5 - 0.6 * t * t * e;
    }
    if (tt_b > 0)
    {
        // f_n = 1 - exp(-x) sum_{k=0}^n x^k/k!, f'_n = b exp(-x) x^n/n!
        const double x = tt_b * r;
        double term = std::exp(-x);
        double f = 1 - term;
        for (int k = 1; k <= 5; ++k)
        {
            term *= x / k;
            f -= term;
            if (k == 3)
            {
                d.f3 = f;
                d.df3 = tt_b * term;
            }
        }
        d.f5 = f;
        d.df5 = tt_b * term;
    }
    return d;
}

struct PimCoefficients
{
    double radial, ci, cj;
};

// At fixed moments, differentiate A (qj u - qi v - mi·mj) + B u v,
// where u = mi·r and v = mj·r. The radial derivatives A'/r and B'/r
// include the product rule for the two distinct Tang–Toennies factors.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PimCoefficients pim_force_coefficients(const PimDamping& d, double r, double r2, double qi, double qj,
                                                  double u, double v, double dot)
{
    const double r3 = r2 * r;
    const double r5 = r3 * r2;
    const double A = d.l3 * d.f3 / r3;
    const double B = 3 * d.l5 * d.f5 / r5;
    const double dA = -3 * d.l5 * d.f3 / r5 + d.l3 * d.df3 / (r3 * r);
    const double dB = -15 * d.l7 * d.f5 / (r5 * r2) + 3 * d.l5 * d.df5 / (r5 * r);
    return {dA * (qj * u - qi * v - dot) + dB * u * v, A * qj + B * v, B * u - A * qi};
}

} // namespace ATV::potentials::internal
