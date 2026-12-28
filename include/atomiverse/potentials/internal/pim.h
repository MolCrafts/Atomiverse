#pragma once
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ATV::potentials::internal
{
inline void check_pim_model(double cutoff, const std::vector<double>& alpha_by_type)
{
    if (!std::isfinite(cutoff) || cutoff <= 0)
        throw std::invalid_argument("PimInducedDipole: cutoff must be finite and > 0");
    for (const double alpha : alpha_by_type)
    {
        if (!std::isfinite(alpha) || alpha < 0)
            throw std::invalid_argument("PimInducedDipole: alpha_by_type entries must be finite and >= 0");
    }
}

inline void check_pim_damping(const std::optional<double>& thole_a, const std::optional<double>& tt_b)
{
    if (thole_a && !(std::isfinite(*thole_a) && *thole_a > 0))
        throw std::invalid_argument("PimInducedDipole: thole_a must be finite and > 0, or std::nullopt for no damping");
    if (tt_b && !(std::isfinite(*tt_b) && *tt_b > 0))
        throw std::invalid_argument("PimInducedDipole: tt_b must be finite and > 0, or std::nullopt for no damping");
}

inline double checked_pim_tol(double tol)
{
    if (!(std::isfinite(tol) && tol > 0))
        throw std::invalid_argument("PimInducedDipole: tol must be finite and > 0");
    return tol;
}

inline int checked_pim_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument("PimInducedDipole: max_iter must be >= 1");
    return max_iter;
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
