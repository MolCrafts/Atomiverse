#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <typeinfo>

#include "../../core/bias/geometry.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::bias::internal {

// Resolve cancellation in a·(b×c) with a nonoverlapping expansion.
// Each of the six signed products contributes at most four doubles.
inline double expanded_triple(const double* a, const double* b,
                              const double* c) {
    double parts[24];
    int size = 0;
    auto add = [&](double x) {
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            // Knuth TwoSum, growing from the least significant part.
            const double y = parts[i], sum = x + y;
            const double v = sum - x;
            const double error = (x - (sum - v)) + (y - v);
            if (error != 0)
                parts[kept++] = error;
            x = sum;
        }
        if (x != 0)
            parts[kept++] = x;
        size = kept;
    };
    auto product = [&](double x, double y, double z) {
        const double xy = x * y;
        for (double factor : {std::fma(x, y, -xy), xy}) {
            const double high = factor * z;
            add(std::fma(factor, z, -high));
            add(high);
        }
    };
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        product(a[i], b[j], c[k]);
        product(-a[i], b[k], c[j]);
    }
    return size ? parts[size - 1] : 0.0;
}

inline double torsion_sine(const dihedral_geom::Geometry& t) {
    const double a[] = {t.b1x, t.b1y, t.b1z};
    const double b[] = {t.b2x, t.b2y, t.b2z};
    const double c[] = {t.b3x, t.b3y, t.b3z};
    double triple = a[0] * t.n2x + a[1] * t.n2y + a[2] * t.n2z;
    // At most five roundings per monomial (including the dot sum).
    // Bound their absolute errors even when the normal itself cancels.
    double scale = 0;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        scale +=
            std::abs(a[i]) * (std::abs(b[j] * c[k]) + std::abs(b[k] * c[j]));
    }
    if (std::abs(triple) <= 4 * std::numeric_limits<double>::epsilon() * scale)
        triple = expanded_triple(a, b, c);
    return triple * t.b2_len * t.n1_inv * t.n2_inv;
}

struct Tuple {
    ATV::bias::internal::Geometry geometry;
    int rows[4];
    int count;

    double scatter(int n, double* grad) const {
        if (grad) {
            std::fill_n(grad, 3 * n, 0.0);
            for (int i = 0; i < count; ++i)
                std::copy_n(geometry.gradient[i], 3, grad + 3 * rows[i]);
        }
        return geometry.value;
    }
};

template <int N>
void resolve(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N],
             std::uint64_t& revision) {
    const auto ids = frame.span(kAtom_tag);
    const int n = frame.nlocal();
    // Frame indices may be partial, stale or include ghosts. Even a valid
    // hit needs a uniqueness check: rebuild_tag_index uses emplace.
    int found[N];
    std::fill_n(found, N, -1);
    for (int row = 0; row < n; ++row)
        for (int i = 0; i < N; ++i)
            if (ids[row] == tags[i]) {
                if (found[i] >= 0)
                    throw std::runtime_error("CV: ambiguous local atom tag");
                found[i] = row;
            }
    if (std::find(found, found + N, -1) != found + N)
        throw std::runtime_error(
            "CV: missing tag, provide all selected atoms locally");
    std::copy_n(found, N, rows);
    revision = frame.row_revision();
}

template <int N>
Tuple compact(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N],
              std::uint64_t& revision, bool derivatives) {
    if (!revision)
        throw std::runtime_error("CV: build() not called");
    if (revision != frame.row_revision())
        resolve(frame, tags, rows, revision);
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    Tuple result{};
    result.count = N;
    double r[N][3];
    for (int i = 0; i < N; ++i) {
        const int row = rows[i];
        result.rows[i] = row;
        r[i][0] = x[row];
        r[i][1] = y[row];
        r[i][2] = z[row];
    }
    if (!ATV::bias::internal::evaluate</*CrossProductAngle=*/true,
                                       torsion_sine>(
            r,
            [&](double& dx, double& dy, double& dz) {
                frame.box.min_image(dx, dy, dz);
            },
            derivatives, result.geometry))
        throw std::runtime_error(
            N == 2   ? "DistanceCV: zero separation"
            : N == 3 ? "AngleCV: zero bond length"
                     : "DihedralCV: colinear dihedral (undefined φ)");
    return result;
}

// Select once at setup. Subclasses may override evaluate() and must not
// inherit their base type's compact evaluator.
struct BuiltinCV {
    template <class Visitor>
    static bool visit(const CollectiveVariable& cv, Visitor visit_tuple) {
        const auto& type = typeid(cv);
        if (type == typeid(DistanceCV))
            visit_tuple(static_cast<const DistanceCV&>(cv).tags_,
                        evaluate<DistanceCV>);
        else if (type == typeid(AngleCV))
            visit_tuple(static_cast<const AngleCV&>(cv).tags_,
                        evaluate<AngleCV>);
        else if (type == typeid(DihedralCV))
            visit_tuple(static_cast<const DihedralCV&>(cv).tags_,
                        evaluate<DihedralCV>);
        else
            return false;
        return true;
    }

  private:
    template <class CV>
    static Tuple evaluate(const CollectiveVariable& base, const Frame& frame,
                          bool derivatives) {
        const auto& cv = static_cast<const CV&>(base);
        return compact(frame, cv.tags_, cv.rows_, cv.revision_, derivatives);
    }
};
} // namespace ATV::cpu::bias::internal
