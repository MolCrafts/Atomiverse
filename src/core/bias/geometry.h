#pragma once

#include "atomiverse/core/dihedral_geom.h"
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_CV_HD __host__ __device__
#else
#define ATV_CV_HD
#endif

namespace ATV::bias::internal {

// Positions relative to atom j, unwrapped along the bonds for virtual work.
struct Geometry {
    double value;
    double offset[4][3]{};
    double gradient[4][3]{};

    // Zero torque gives W_ab = W_ba. Use the contraction with smaller
    // absolute terms to limit cancellation near planar torsions.
    ATV_CV_HD void virial(int count, double scale, double* v) const {
        double transpose[3]{}, upper_norm[3]{}, lower_norm[3]{};
        for (int i = 0; i < count; ++i) {
            const auto* r = offset[i];
            const auto* g = gradient[i];
            const double x = scale * g[0], y = scale * g[1], z = scale * g[2];
            v[0] += r[0] * x;
            v[1] += r[1] * y;
            v[2] += r[2] * z;
            const double upper[] = {r[0] * y, r[0] * z, r[1] * z};
            const double lower[] = {r[1] * x, r[2] * x, r[2] * y};
            for (int j = 0; j < 3; ++j) {
                v[3 + j] += upper[j];
                transpose[j] += lower[j];
                upper_norm[j] += fabs(upper[j]);
                lower_norm[j] += fabs(lower[j]);
            }
        }
        for (int j = 0; j < 3; ++j)
            if (lower_norm[j] < upper_norm[j])
                v[3 + j] = transpose[j];
    }
};

ATV_CV_HD inline double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Distance and angle share the vertex-to-first leg. A collinear angle
// retains its value and zero gradients, as in the dense CV protocol.
template <bool CrossProductAngle = false, int N, class MinImage,
          class TorsionSine = decltype(nullptr)>
#if !defined(__CUDACC__) && !defined(__HIPCC__)
[[gnu::always_inline]]
#endif
ATV_CV_HD inline bool evaluate(const double (&r)[N][3], MinImage image,
                               bool derivatives, Geometry& out,
                               TorsionSine torsion_sine = nullptr) {
    static_assert(N >= 2 && N <= 4);
    auto& a = out.offset[0];
    auto& b = out.offset[2];
    auto& g = out.gradient;
    if constexpr (N == 4) {
        dihedral_geom::Geometry t;
        if (!dihedral_geom::fill(r[0][0], r[0][1], r[0][2], r[1][0], r[1][1],
                                 r[1][2], r[2][0], r[2][1], r[2][2], r[3][0],
                                 r[3][1], r[3][2], image, t))
            return false;
        // The raw cross product can produce either signed zero at trans.
        // The filtered evaluator already returns +0 for exact planarity.
        // Its -0 means a negative orientation underflowed on normalization.
        double sine = t.sin_phi == 0 ? 0.0 : t.sin_phi;
        if constexpr (!std::is_same_v<TorsionSine, decltype(nullptr)>)
            sine = torsion_sine(t, r);
        out.value = atan2(sine, t.cos_phi);
        if (!derivatives)
            return true;
        const double first[] = {t.b1x, t.b1y, t.b1z};
        const double middle[] = {t.b2x, t.b2y, t.b2z};
        const double last[] = {t.b3x, t.b3y, t.b3z};
        const double n1[] = {t.n1x, t.n1y, t.n1z};
        const double n2[] = {t.n2x, t.n2y, t.n2z};
        const double l2 = dot(middle, middle), l = sqrt(l2);
        const double p = dot(first, middle) / l2, q = dot(last, middle) / l2;
        // Differentiate the signed angle directly, even at sin(phi)=0.
        for (int d = 0; d < 3; ++d) {
            a[d] = -first[d];
            b[d] = middle[d];
            out.offset[3][d] = middle[d] + last[d];
            g[0][d] = -l * t.n1_inv * t.n1_inv * n1[d];
            g[3][d] = l * t.n2_inv * t.n2_inv * n2[d];
            const double s = -p * g[0][d] + q * g[3][d];
            g[1][d] = s - g[0][d];
            g[2][d] = -s - g[3][d];
        }
    } else {
        for (int d = 0; d < 3; ++d)
            a[d] = r[0][d] - r[1][d];
        image(a[0], a[1], a[2]);
        const double ra = sqrt(dot(a, a));
        if (!(ra > 0))
            return false;
        if constexpr (N == 2) {
            out.value = ra;
            if (derivatives)
                for (int d = 0; d < 3; ++d) {
                    g[0][d] = a[d] / ra;
                    g[1][d] = -g[0][d];
                }
        } else {
            for (int d = 0; d < 3; ++d)
                b[d] = r[2][d] - r[1][d];
            image(b[0], b[1], b[2]);
            const double rb = sqrt(dot(b, b));
            if (!(rb > 0))
                return false;
            if constexpr (CrossProductAngle) {
                // The cosine can round to ±1 while the plane is still defined.
                double n[3];
                // Compensate the rounded second product in each determinant.
                // A single fused subtraction can leave a residual even for
                // opposite legs, which normalization would turn into a force.
                for (int d = 0; d < 3; ++d) {
                    const int j = (d + 1) % 3, k = (d + 2) % 3;
                    const double product = a[k] * b[j];
                    n[d] =
                        fma(a[j], b[k], -product) + fma(-a[k], b[j], product);
                }
                const double area = sqrt(dot(n, n));
                out.value = atan2(area, dot(a, b));
                if (!derivatives || area == 0)
                    return true;
                for (double& component : n)
                    component /= area;
                // With unit normal n, the endpoint derivatives are
                // (a × n)/|a|² and (n × b)/|b|².
                dihedral_geom::cross(a[0], a[1], a[2], n[0], n[1], n[2],
                                     g[0][0], g[0][1], g[0][2]);
                dihedral_geom::cross(n[0], n[1], n[2], b[0], b[1], b[2],
                                     g[2][0], g[2][1], g[2][2]);
                const double aa = dot(a, a), bb = dot(b, b);
                for (int d = 0; d < 3; ++d) {
                    g[0][d] /= aa;
                    g[2][d] /= bb;
                    g[1][d] = -g[0][d] - g[2][d];
                }
                return true;
            }
            const double c = fmax(-1.0, fmin(1.0, dot(a, b) / (ra * rb)));
            out.value = acos(c);
            if (!derivatives)
                return true;
            const double sine = sin(out.value);
            if (sine < 1e-12)
                return true;
            for (int d = 0; d < 3; ++d) {
                const double u = a[d] / ra, v = b[d] / rb;
                g[0][d] = (c * u - v) / (ra * sine);
                g[2][d] = (c * v - u) / (rb * sine);
                g[1][d] = -g[0][d] - g[2][d];
            }
        }
    }
    return true;
}

} // namespace ATV::bias::internal
#undef ATV_CV_HD
