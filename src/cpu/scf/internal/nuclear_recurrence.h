// Recurrences for overlap and nuclear attraction and their center derivatives.
#pragma once
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/rys_roots.h"
#include <array>

namespace ATV::cpu::scf::internal::nuclear
{
// Two momentum and two centre derivatives can raise the total degree by four.
constexpr int levels = 2 * kMaxLOrbital + 5;
struct Recurrence
{
    double g[3][levels][levels];
    std::array<double, 3> moments(const int* i, const int* j) const
    {
        // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.ArraySubscript): callers pass rows of fill_cart_comps
        return {g[0][i[0]][j[0]], g[1][i[1]][j[1]], g[2][i[2]][j[2]]};
    }

    void build(int lj, int order, const double* p, const double* a, const double* b, double variance, double factor)
    {
        for (int x = 0; x < 3; ++x)
        {
            auto& v = g[x];
            v[0][0] = x == 2 ? factor : 1.;
            if (order)
                v[1][0] = (p[x] - a[x]) * v[0][0];
            for (int i = 1; i < order; ++i)
                v[i + 1][0] = i * variance * v[i - 1][0] + (p[x] - a[x]) * v[i][0];
            for (int j = 1; j <= lj; ++j)
            {
                for (int i = 0; i <= order - j; ++i)
                    v[i][j] = v[i + 1][j - 1] + (a[x] - b[x]) * v[i][j - 1];
            }
        }
    }
};
// Nabla operators (electronic derivatives, before the nuclear sign).
inline double di(const double v[levels][levels], int i, int j, double a)
{
    return (i ? i * v[i - 1][j] : 0.) - 2 * a * v[i + 1][j];
}
inline double dj(const double v[levels][levels], int i, int j, double b)
{
    return (j ? j * v[i][j - 1] : 0.) - 2 * b * v[i][j + 1];
}
inline double lapj(const double v[levels][levels], int i, int j, double b)
{
    // g2 = D_J(g0), g3 = D_J(g2): the same derivative operator applied twice,
    // evaluated lazily from the shared g0 table.
    return (j ? j * dj(v, i, j - 1, b) : 0.) - 2 * b * dj(v, i, j + 1, b);
}
inline double lapi(const double v[levels][levels], int i, int j, double a)
{
    return (i ? i * di(v, i - 1, j, a) : 0.) - 2 * a * di(v, i + 1, j, a);
}
inline double di_lapj(const double v[levels][levels], int i, int j, double a, double b)
{
    return (i ? i * lapj(v, i - 1, j, b) : 0.) - 2 * a * lapj(v, i + 1, j, b);
}
inline double dj_lapi(const double v[levels][levels], int i, int j, double a, double b)
{
    return (j ? j * lapi(v, i, j - 1, a) : 0.) - 2 * b * lapi(v, i, j + 1, a);
}

// One table per root, shared by every shifted moment. order includes all
// derivative raises, so 2*nr-1 covers the polynomial.
template <class Consume>
inline void integrate(int lj, int order, double z, const double* p, const double* a, const double* b, const double* c,
                      double factor, Consume consume, double theta = 1.)
{
    const int nr = order / 2 + 1;
    double x = 0;
    for (int t = 0; t < 3; ++t)
        x += (c[t] - p[t]) * (c[t] - p[t]);
    double u[levels / 2 + 1];
    double w[levels / 2 + 1];
    native::rys_roots(nr, z * theta * x, u, w);
    Recurrence g; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
    for (int r = 0; r < nr; ++r)
    {
        const double ru = theta * u[r] / (1 + u[r]);
        double q[3];
        for (int t = 0; t < 3; ++t)
            q[t] = p[t] + ru * (c[t] - p[t]);
        g.build(lj, order, q, a, b, .5 / z * (1 - ru), factor * w[r]);
        consume(g);
    }
}

// Mixed spatial derivative on one leg of the pVp dot product.
inline double didj(const double v[levels][levels], int i, int j, double a, double b)
{
    return (i ? i * dj(v, i - 1, j, b) : 0.) - 2 * a * dj(v, i + 1, j, b);
}
} // namespace ATV::cpu::scf::internal::nuclear
