#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ATV::potentials::internal {
inline void validate_pim(double cutoff,
                         const std::vector<double>& alpha_by_type,
                         double thole_a, double pol_tol, int pol_max_iter) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PimInducedDipole: cutoff must be > 0");
    if (!(thole_a >= 0.0))
        throw std::invalid_argument("PimInducedDipole: thole_a must be >= 0");
    if (!(pol_tol > 0.0) || pol_max_iter < 1)
        throw std::invalid_argument("PimInducedDipole: invalid SCC params");
    for (double a : alpha_by_type) {
        if (!(a >= 0.0) || !std::isfinite(a))
            throw std::invalid_argument(
                "PimInducedDipole: alpha_by_type entries must be >= 0");
    }
}

// λ3 and λ5 multiply the permanent and induced fields. The force
// also needs λ7 and the radial derivatives of the TT factors.
struct PimDamping {
    double l3 = 1, l5 = 1, l7 = 1;
    double f3 = 1, f5 = 1, df3 = 0, df5 = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PimDamping pim_damping(double r, double scale, double tt_b) {
    PimDamping d;
    if (scale > 0) {
        const double t = scale * r * r * r;
        const double e = std::exp(-t);
        d.l3 = 1 - e;
        d.l5 = d.l3 - t * e;
        d.l7 = d.l5 - 0.6 * t * t * e;
    }
    if (tt_b > 0) {
        // f_n = 1 - exp(-x) sum_{k=0}^n x^k/k!, f'_n = b exp(-x) x^n/n!
        const double x = tt_b * r;
        double term = std::exp(-x);
        double f = 1 - term;
        for (int k = 1; k <= 5; ++k) {
            term *= x / k;
            f -= term;
            if (k == 3) {
                d.f3 = f;
                d.df3 = tt_b * term;
            }
        }
        d.f5 = f;
        d.df5 = tt_b * term;
    }
    return d;
}

} // namespace ATV::potentials::internal
