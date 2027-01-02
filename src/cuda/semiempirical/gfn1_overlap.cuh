#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include <cmath>
#include <numbers>

namespace ATV::cuda::semiempirical::internal
{
// The five real d polynomials are D^T H D / 2, normalized relative to
// a Cartesian square. Apply their traceless Hessians without a dense lookup.
struct Gfn1Harmonic
{
    using Vec = Gfn1Geometry::Vector;
    double value = 1;
    Vec grad{};

    __device__ static Vec hessian(int component, Vec v)
    {
        constexpr double t = std::numbers::sqrt3;
        const auto [x, y, z] = v.x;
        switch (component)
        {
        case 0:
            return {{t * x, -t * y, 0}};
        case 1:
            return {{x, y, -2 * z}};
        case 2:
            return {{t * y, t * x, 0}};
        case 3:
            return {{t * z, 0, t * x}};
        default:
            return {{0, t * z, t * y}};
        }
    }

    __device__ static double dot(Vec a, Vec b) { return a.x[0] * b.x[0] + a.x[1] * b.x[1] + a.x[2] * b.x[2]; }

    __device__ Gfn1Harmonic(int size, int component, Vec d)
    {
        if (size == 5)
        {
            grad = hessian(component, d);
            value = 0.5 * dot(d, grad);
        }
        else if (size == 3)
        {
            value = d.x[component];
            grad.x[component] = 1;
        }
    }
};

// Wick expansion at the Gaussian product centre. Each cross contraction
// removes one displacement factor from both harmonics. The second uses
// H_i : H_j = 6 delta_ij. Slopes are twice the derivatives w.r.t. |D|^2.
struct Gfn1Overlap
{
    using G = Gfn1Geometry;
    double radial = 0, cross = 0, second = 0;
    double dr = 0, dc = 0, ds = 0;

    __device__ Gfn1Overlap(const G::Primitive* primitives, G::Shell u, G::Shell v, double rr)
    {
        for (int i = u.first; i < u.first + u.count; ++i)
        {
            const auto p = primitives[i];
            for (int j = v.first; j < v.first + v.count; ++j)
            {
                const auto q = primitives[j];
                if (electronic::internal::screen_primitive(p.exponent, q.exponent, rr))
                    continue;
                const double inv = 1 / (p.exponent + q.exponent);
                const double left = -q.exponent * inv;
                const double right = p.exponent * inv;
                const double mu = p.exponent * q.exponent * inv;
                const double norm = std::numbers::pi * inv;
                double term = p.coefficient * q.coefficient * norm * sqrt(norm) * exp(-mu * rr);
                if (u.size == 5 && v.size == 5)
                {
                    const double moment = 0.75 * inv * inv * term;
                    second += moment;
                    ds -= 2 * mu * moment;
                }
                if (u.size == 5)
                    term *= left;
                if (v.size == 5)
                    term *= right;
                if (u.size != 1 && v.size != 1)
                {
                    const double moment = 0.5 * inv * term;
                    cross += moment;
                    dc -= 2 * mu * moment;
                }
                if (u.size != 1)
                    term *= left;
                if (v.size != 1)
                    term *= right;
                radial += term;
                dr -= 2 * mu * term;
            }
        }
    }

    template <bool deriv>
    __device__ double value(int a, int b, int x, int y, G::Vector d, G::Vector& gradient) const
    {
        const Gfn1Harmonic u(a, x, d);
        const Gfn1Harmonic v(b, y, d);
        const double product = u.value * v.value;
        const double dot = Gfn1Harmonic::dot(u.grad, v.grad);
        if constexpr (deriv)
        {
            const double slope = dr * product + dc * dot + (x == y ? ds : 0.);
            const auto du = a == 5 ? Gfn1Harmonic::hessian(x, v.grad) : G::Vector{};
            const auto dv = b == 5 ? Gfn1Harmonic::hessian(y, u.grad) : G::Vector{};
            for (int k = 0; k < 3; ++k)
            {
                gradient.x[k] = slope * d.x[k] + radial * (u.grad.x[k] * v.value + v.grad.x[k] * u.value) +
                                cross * (du.x[k] + dv.x[k]);
            }
        }
        return radial * product + cross * dot + (x == y ? second : 0.);
    }
};

// <u| F dot (r - (A+B)/2) |v> on real harmonics. The Gaussian product center
// lies rho (A-B) from the midpoint. Its fluctuation contracts F with one
// harmonic, which lowers that harmonic by one order. The derivative is taken
// with respect to A-B.
template <bool deriv>
__device__ double field_moment(const Gfn1Geometry::Primitive* primitives, Gfn1Geometry::Shell a, Gfn1Geometry::Shell b,
                               int x, int y, Gfn1Geometry::Vector d, double rr, Gfn1Geometry::Vector field,
                               Gfn1Geometry::Vector& gradient)
{
    using Vec = Gfn1Geometry::Vector;
    const auto dot = [](Vec r, Vec s) { return Gfn1Harmonic::dot(r, s); };
    const auto bend = [](int size, int component, Vec v) {
        return size == 5 ? Gfn1Harmonic::hessian(component, v) : Vec{};
    };
    const Gfn1Harmonic unit_a(a.size, x, d);
    const Gfn1Harmonic unit_b(b.size, y, d);
    const Vec fa = bend(a.size, x, field);
    const Vec fb = bend(b.size, y, field);
    const double fd = dot(field, d);
    double total = 0;
    for (int i = a.first; i < a.first + a.count; ++i)
    {
        const auto p = primitives[i];
        for (int j = b.first; j < b.first + b.count; ++j)
        {
            const auto q = primitives[j];
            if (electronic::internal::screen_primitive(p.exponent, q.exponent, rr))
                continue;
            const double inv = 1 / (p.exponent + q.exponent);
            const double mu = p.exponent * q.exponent * inv;
            const double norm = std::numbers::pi * inv;
            const double base = p.coefficient * q.coefficient * norm * sqrt(norm) * exp(-mu * rr);
            const double rho = 0.5 * (p.exponent - q.exponent) * inv;
            const double spread = 0.5 * inv;
            // Harmonics and their gradients at the product center.
            const double left = -q.exponent * inv;
            const double right = p.exponent * inv;
            const auto shrink = [](const Gfn1Harmonic& h, int size, double t, double& value, Vec& grad) {
                const double slope = size == 5 ? t : 1.;
                value = size == 1 ? 1. : h.value * slope * t;
                for (int k = 0; k < 3; ++k)
                    grad.x[k] = h.grad.x[k] * slope;
            };
            double u = 0;
            double v = 0;
            Vec du;
            Vec dv;
            shrink(unit_a, a.size, left, u, du);
            shrink(unit_b, b.size, right, v, dv);
            const double second = a.size == 5 && b.size == 5 && x == y ? 3 * spread * spread : 0.;
            const double overlap = u * v + spread * dot(du, dv) + second;
            const double fu = dot(field, du);
            const double fv = dot(field, dv);
            const double moment =
                rho * fd * overlap + spread * (fu * v + u * fv + spread * (dot(fa, dv) + dot(du, fb)));
            total += base * moment;
            if constexpr (deriv)
            {
                const Vec huv = bend(a.size, x, dv);
                const Vec hvu = bend(b.size, y, du);
                const Vec hvf = bend(b.size, y, fa);
                const Vec huf = bend(a.size, x, fb);
                for (int k = 0; k < 3; ++k)
                {
                    const double doverlap =
                        left * du.x[k] * v + right * u * dv.x[k] + spread * (left * huv.x[k] + right * hvu.x[k]);
                    const double lowered = left * (fa.x[k] * v + du.x[k] * fv) + right * (fu * dv.x[k] + u * fb.x[k]) +
                                           spread * (right * hvf.x[k] + left * huf.x[k]);
                    gradient.x[k] += base * (rho * (field.x[k] * overlap + fd * doverlap) + spread * lowered -
                                             2 * mu * d.x[k] * moment);
                }
            }
        }
    }
    return total;
}
} // namespace ATV::cuda::semiempirical::internal
