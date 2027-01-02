#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_DFTB_HD __host__ __device__
#else
#define ATV_DFTB_HD
#endif

namespace ATV::semiempirical::internal
{

// One first-order correction to the occupied projector. Keeping the low
// parts through the final contraction matters for weak interlayer forces.
// Matrices are column major. Only the first occ columns need refinement.
struct Dftb0Density
{
    std::ptrdiff_t n, occ;
    const double *c, *eps;

    // TwoSum and the FMA product remainder. The rounded product must
    // remain separate from the addition even with contraction enabled.
    struct Sum
    {
        double hi = 0, lo = 0;

        ATV_DFTB_HD void add(double x)
        {
            double s = hi + x;
            double b = s - hi;
            lo += (hi - (s - b)) + (x - b);
            hi = s;
        }

        ATV_DFTB_HD void product(double x, double y)
        {
            double p = ::fma(x, y, 0.0);
            lo += ::fma(x, y, -p);
            add(p);
        }
    };

    // A tile spans adjacent rows of one column. Only independent outputs
    // are interleaved, so each compensated sum keeps its original order.
    // An optional sorted index omits only columns zero throughout the tile
    // in both H and S.
    template <int Width = 1>
    ATV_DFTB_HD void residual(std::ptrdiff_t id, const double* h, const double* s, double* sc, double* low, double* r,
                              const int* columns = nullptr, int count = 0) const
    {
        auto i = id % n;
        auto j = id / n;
        Sum hc[Width];
        Sum overlap[Width];
        for (int q = 0; q < (columns ? count : n); ++q)
        {
            const int k = columns ? columns[q] : q;
            const double u = c[k + n * j];
            for (int t = 0; t < Width; ++t)
            {
                hc[t].product(h[i + t + n * k], u);
                overlap[t].product(s[i + t + n * k], u);
            }
        }
        for (int t = 0; t < Width; ++t)
        {
            sc[id + t] = overlap[t].hi;
            low[id + t] = overlap[t].lo;
            hc[t].product(-eps[j], overlap[t].hi);
            r[id + t] = hc[t].hi + (hc[t].lo - eps[j] * overlap[t].lo);
        }
    }

    // X and Y correct Cocc and Cocc*eps respectively in the MO basis.
    // No division within an occupied multiplet. An unresolved Fermi
    // degeneracy keeps the eigensolver's choice of occupied space.
    // Pass ct = transpose(c) for contiguous access across a CPU tile.
    template <int Width = 1>
    ATV_DFTB_HD void correction(std::ptrdiff_t id, const double* sc, const double* low, const double* r, double* x,
                                double* y, const double* ct = nullptr) const
    {
        auto i = id % n;
        auto j = id / n;
        double v[Width]{};
        Sum metric[Width];
        // Select once per tile so the projection loop can vectorize
        // across rows. A straddling tile needs the metric for its prefix.
        auto project = [&]<bool WithMetric> {
            for (int k = 0; k < n; ++k)
            {
                for (int t = 0; t < Width; ++t)
                {
                    double u = ct ? ct[i + t + n * k] : c[k + n * (i + t)];
                    v[t] += u * r[k + n * j];
                    if constexpr (WithMetric)
                    {
                        metric[t].product(u, sc[k + n * j]);
                        metric[t].lo += u * low[k + n * j];
                    }
                }
            }
        };
        if (i < occ)
        {
            project.template operator()<true>();
        }
        else
        {
            project.template operator()<false>();
        }
        for (int t = 0; t < Width; ++t)
        {
            if (i + t < occ)
            {
                metric[t].add(-static_cast<double>(i + t == j));
                x[id + t] = -0.5 * (metric[t].hi + metric[t].lo);
                y[id + t] = v[t] + eps[i + t] * x[id + t];
            }
            else
            {
                double gap = eps[j] - eps[i + t];
                x[id + t] = fabs(gap) > 1e-10 ? v[t] / gap : 0;
                y[id + t] = eps[j] * x[id + t];
            }
        }
    }

    template <int Width = 1>
    ATV_DFTB_HD void contract(std::ptrdiff_t id, const double* cx, const double* cy, double* p, double* w) const
    {
        auto i = id % n;
        auto j = id / n;
        Sum density[Width];
        Sum weighted[Width];
        for (int k = 0; k < occ; ++k)
        {
            auto b = j + n * k;
            for (int t = 0; t < Width; ++t)
            {
                auto a = i + t + n * k;
                density[t].product(c[a], c[b]);
                density[t].lo += cx[a] * c[b] + c[a] * cx[b];
                double e = ::fma(eps[k], c[a], 0.0);
                weighted[t].product(e, c[b]);
                weighted[t].lo += (::fma(eps[k], c[a], -e) + cy[a]) * c[b] + e * cx[b];
            }
        }
        for (int t = 0; t < Width; ++t)
        {
            p[id + t] = 2 * (density[t].hi + density[t].lo);
            w[id + t] = 2 * (weighted[t].hi + weighted[t].lo);
        }
    }
};
} // namespace ATV::semiempirical::internal
#undef ATV_DFTB_HD
