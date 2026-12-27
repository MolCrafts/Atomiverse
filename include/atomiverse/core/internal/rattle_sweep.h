/// @file core/internal/rattle_sweep.h
/// @brief Coupled position and velocity corrections for a constraint cluster.
#pragma once
#include <cmath>

namespace ATV::md::internal {
// Each row measures along r and updates along direction. Solve small coupled
// blocks together, as in LAMMPS FixRattle::vrattle3 and vrattle3angle.
// The position Jacobian need not be symmetric after drift.
template <class Equation, class Apply, class SharedMass>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double rattle_sweep(int begin, int end, bool coupled, double tol,
                               Equation equation, Apply apply,
                               SharedMass shared_mass) {
    const auto diagonal = [&](int k, const auto& row) {
        return shared_mass(k, k) * row.coefficient(row);
    };
    if (coupled && end - begin == 2) {
        const int p = begin, q = p + 1;
        const auto a = equation(p), b = equation(q);
        const double worst = fmax(a.error, b.error);
        if (worst <= tol)
            return worst;
        const double shared = shared_mass(p, q);
        const double aa = diagonal(p, a), bb = diagonal(q, b);
        const double ab = shared * a.coefficient(b),
                     ba = shared * b.coefficient(a);
        const double det = aa * bb - ab * ba;
        if (fabs(det) > 1e-12 * (fabs(aa * bb) + fabs(ab * ba))) {
            apply(p, a.direction, (bb * a.rhs - ab * b.rhs) / det);
            apply(q, b.direction, (aa * b.rhs - ba * a.rhs) / det);
            return worst;
        }
    }
    if (coupled && end - begin == 3) {
        const int p = begin, q = p + 1, t = p + 2;
        const auto a = equation(p), b = equation(q), c = equation(t);
        const double worst = fmax(a.error, fmax(b.error, c.error));
        if (worst <= tol)
            return worst;

        const double pq = shared_mass(p, q), pt = shared_mass(p, t),
                     qt = shared_mass(q, t);
        const double aa = diagonal(p, a), bb = diagonal(q, b),
                     cc = diagonal(t, c);
        const double ab = pq * a.coefficient(b), ba = pq * b.coefficient(a);
        const double ac = pt * a.coefficient(c), ca = pt * c.coefficient(a);
        const double bc = qt * b.coefficient(c), cb = qt * c.coefficient(b);

        // Expand along the first row. Scale the singularity check by
        // all six determinant terms so cancellation inside a minor counts.
        const double d0 = bb * cc - bc * cb;
        const double d1 = bc * ca - ba * cc;
        const double d2 = ba * cb - bb * ca;
        const double det = aa * d0 + ab * d1 + ac * d2;
        const double scale = fabs(aa) * (fabs(bb * cc) + fabs(bc * cb))
                             + fabs(ab) * (fabs(bc * ca) + fabs(ba * cc))
                             + fabs(ac) * (fabs(ba * cb) + fabs(bb * ca));
        if (fabs(det) > 1e-12 * scale) {
            const double u = b.rhs * cc - bc * c.rhs;
            const double v = bb * c.rhs - b.rhs * cb;
            const double w = ba * c.rhs - b.rhs * ca;
            apply(p, a.direction, (a.rhs * d0 - ab * u - ac * v) / det);
            apply(q, b.direction, (aa * u + a.rhs * d1 + ac * w) / det);
            apply(t, c.direction, (aa * v - ab * w + a.rhs * d2) / det);
            return worst;
        }
    }
    // General Gauss-Seidel sweep, also used for a nearly singular block.
    double worst = 0;
    for (int k = begin; k < end; ++k) {
        const auto row = equation(k);
        worst = fmax(worst, row.error);
        if (row.error <= tol)
            continue;
        const double denom = diagonal(k, row);
        if (fabs(denom) > row.min_diagonal)
            apply(k, row.direction, row.rhs / denom);
    }
    return worst;
}
} // namespace ATV::md::internal
