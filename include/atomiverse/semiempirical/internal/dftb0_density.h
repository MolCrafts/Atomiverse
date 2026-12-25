#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_DFTB_HD __host__ __device__
#else
#define ATV_DFTB_HD
#endif

namespace ATV::semiempirical::internal {

// One first-order correction to the occupied projector. Keeping the low
// parts through the final contraction matters for weak interlayer forces.
// Matrices are column major. Only the first occ columns need refinement.
struct Dftb0Density {
    std::ptrdiff_t n, occ;
    const double *c, *eps;

    // TwoSum and the FMA product remainder. The rounded product must
    // remain separate from the addition even with contraction enabled.
    struct Sum {
        double hi = 0, lo = 0;

        ATV_DFTB_HD void add(double x) {
            double s = hi + x;
            double b = s - hi;
            lo += (hi - (s - b)) + (x - b);
            hi = s;
        }

        ATV_DFTB_HD void product(double x, double y) {
            double p = ::fma(x, y, 0.0);
            lo += ::fma(x, y, -p);
            add(p);
        }
    };

    ATV_DFTB_HD void residual(std::ptrdiff_t id, const double* h,
                              const double* s, double* sc, double* low,
                              double* r) const {
        auto i = id % n, j = id / n;
        Sum hc, overlap;
        for (int k = 0; k < n; ++k) {
            hc.product(h[i + n * k], c[k + n * j]);
            overlap.product(s[i + n * k], c[k + n * j]);
        }
        sc[id] = overlap.hi;
        low[id] = overlap.lo;
        hc.product(-eps[j], overlap.hi);
        r[id] = hc.hi + (hc.lo - eps[j] * overlap.lo);
    }

    // X and Y correct Cocc and Cocc*eps respectively in the MO basis.
    // No division within an occupied multiplet. An unresolved Fermi
    // degeneracy keeps the eigensolver's choice of occupied space.
    ATV_DFTB_HD void correction(std::ptrdiff_t id, const double* sc,
                                const double* low, const double* r, double* x,
                                double* y) const {
        auto i = id % n, j = id / n;
        double v = 0;
        Sum metric;
        for (int k = 0; k < n; ++k) {
            double u = c[k + n * i];
            v += u * r[k + n * j];
            if (i < occ) {
                metric.product(u, sc[k + n * j]);
                metric.lo += u * low[k + n * j];
            }
        }
        if (i < occ) {
            metric.add(-double(i == j));
            double t = metric.hi + metric.lo;
            x[id] = -0.5 * t;
            y[id] = v + eps[i] * x[id];
        } else {
            double gap = eps[j] - eps[i];
            x[id] = fabs(gap) > 1e-10 ? v / gap : 0;
            y[id] = eps[j] * x[id];
        }
    }

    ATV_DFTB_HD void contract(std::ptrdiff_t id, const double* cx,
                              const double* cy, double* p, double* w) const {
        auto i = id % n, j = id / n;
        Sum density, weighted;
        for (int k = 0; k < occ; ++k) {
            auto a = i + n * k, b = j + n * k;
            density.product(c[a], c[b]);
            density.lo += cx[a] * c[b] + c[a] * cx[b];
            double e = ::fma(eps[k], c[a], 0.0);
            weighted.product(e, c[b]);
            weighted.lo += (::fma(eps[k], c[a], -e) + cy[a]) * c[b] + e * cx[b];
        }
        p[id] = 2 * (density.hi + density.lo);
        w[id] = 2 * (weighted.hi + weighted.lo);
    }
};
} // namespace ATV::semiempirical::internal
#undef ATV_DFTB_HD
