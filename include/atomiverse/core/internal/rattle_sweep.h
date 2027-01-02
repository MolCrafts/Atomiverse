/// @file core/internal/rattle_sweep.h
/// @brief Coupled position and velocity corrections for a constraint cluster.
#pragma once
#include <cmath>

namespace ATV::md::internal
{
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_RATTLE_HD __host__ __device__
#elif defined(__GNUC__)
#define ATV_RATTLE_HD [[gnu::always_inline]]
#else
#define ATV_RATTLE_HD
#endif

struct RattleBond
{
    int i, j;

    // Keep sequential position impulses for a three-arm star, since
    // moving the center changes every arm.
    [[nodiscard]] ATV_RATTLE_HD bool forms_star(RattleBond b, RattleBond c) const
    {
        const auto center = [&](int k) { return (b.i == k || b.j == k) && (c.i == k || c.j == k); };
        return center(i) || center(j);
    }

    // Signed inverse mass of the shared endpoint, zero for disjoint rows.
    template <class T>
    [[nodiscard]] ATV_RATTLE_HD T shared_mass(RattleBond b, T imi, T imj) const
    {
        return imi * ((i == b.i) - (i == b.j)) + imj * ((j == b.j) - (j == b.i));
    }
};

// Each row measures along r and updates along direction. Solve small coupled
// blocks together (three sites, with or without the angle constraint). The
// position Jacobian need not be symmetric after drift.
template <bool SequentialFallback = true, class Equation, class Apply, class SharedMass>
ATV_RATTLE_HD inline double rattle_sweep(int begin, int end, bool coupled, double tol, Equation equation, Apply apply,
                                         SharedMass shared_mass)
{
    constexpr double failure = HUGE_VAL; // infinity; std::numeric_limits is host code
    if (coupled && end - begin == 2)
    {
        const int p = begin;
        const int q = p + 1;
        const auto a = equation(p);
        const auto b = equation(q);
        if (!std::isfinite(a.error) || !std::isfinite(b.error))
            return failure;
        const double worst = a.error > b.error ? a.error : b.error;
        if (worst <= tol)
            return worst;
        const double shared = shared_mass(p, q);
        const double aa = shared_mass(p, p) * a.coefficient(a);
        const double bb = shared_mass(q, q) * b.coefficient(b);
        const double ab = shared * a.coefficient(b);
        const double ba = shared * b.coefficient(a);
        const double det = aa * bb - ab * ba;
        if (fabs(det) > 1e-12 * (fabs(aa * bb) + fabs(ab * ba)))
        {
            apply(p, a.direction, (bb * a.rhs - ab * b.rhs) / det);
            apply(q, b.direction, (aa * b.rhs - ba * a.rhs) / det);
            return worst;
        }
    }
    if (coupled && end - begin == 3)
    {
        const int p = begin;
        const int q = p + 1;
        const int t = p + 2;
        const auto a = equation(p);
        const auto b = equation(q);
        const auto c = equation(t);
        if (!std::isfinite(a.error) || !std::isfinite(b.error) || !std::isfinite(c.error))
            return failure;
        const double ab_error = a.error > b.error ? a.error : b.error;
        const double worst = ab_error > c.error ? ab_error : c.error;
        if (worst <= tol)
            return worst;

        const double pq = shared_mass(p, q);
        const double pt = shared_mass(p, t);
        const double qt = shared_mass(q, t);
        const double aa = shared_mass(p, p) * a.coefficient(a);
        const double bb = shared_mass(q, q) * b.coefficient(b);
        const double cc = shared_mass(t, t) * c.coefficient(c);
        const double ab = pq * a.coefficient(b);
        const double ba = pq * b.coefficient(a);
        const double ac = pt * a.coefficient(c);
        const double ca = pt * c.coefficient(a);
        const double bc = qt * b.coefficient(c);
        const double cb = qt * c.coefficient(b);

        // Expand along the first row. Scale the singularity check by
        // all six determinant terms so cancellation inside a minor counts.
        const double d0 = bb * cc - bc * cb;
        const double d1 = bc * ca - ba * cc;
        const double d2 = ba * cb - bb * ca;
        const double det = aa * d0 + ab * d1 + ac * d2;
        const double scale = fabs(aa) * (fabs(bb * cc) + fabs(bc * cb)) + fabs(ab) * (fabs(bc * ca) + fabs(ba * cc)) +
                             fabs(ac) * (fabs(ba * cb) + fabs(bb * ca));
        if (fabs(det) > 1e-12 * scale)
        {
            const double u = b.rhs * cc - bc * c.rhs;
            const double v = bb * c.rhs - b.rhs * cb;
            const double w = ba * c.rhs - b.rhs * ca;
            apply(p, a.direction, (a.rhs * d0 - ab * u - ac * v) / det);
            apply(q, b.direction, (aa * u + a.rhs * d1 + ac * w) / det);
            apply(t, c.direction, (aa * v - ab * w + a.rhs * d2) / det);
            return worst;
        }
    }
    // A register-local trial can instead restart from untouched endpoints.
    if constexpr (!SequentialFallback)
    {
        if (end - begin > 1)
            return failure;
    }
    // General Gauss-Seidel sweep, also used for a nearly singular block.
    double worst = 0;
    for (int k = begin; k < end; ++k)
    {
        const auto row = equation(k);
        if (!std::isfinite(row.error))
            return failure;
        worst = worst > row.error ? worst : row.error;
        if (row.error <= tol)
            continue;
        const double denom = shared_mass(k, k) * row.coefficient(row);
        if (fabs(denom) > row.min_diagonal)
            apply(k, row.direction, row.rhs / denom);
    }
    return worst;
}
#undef ATV_RATTLE_HD
} // namespace ATV::md::internal
