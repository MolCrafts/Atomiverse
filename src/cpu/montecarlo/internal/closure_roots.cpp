#include "atomiverse/cpu/montecarlo/internal/closure_roots.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ATV::cpu::mc::internal {
namespace {
struct Circle {
    Vec3 center, e, f;
    double radius;
};

using Triple = std::array<double, 3>;

struct Isolation {
    Triple angle;
    double radius, error;
};

// Bound half squared distance F between consecutive circles. In the
// infinity norm, |F''| <= (ri+rj)|ci-cj| + 4 ri rj. Thus on a cube of
// radius h, each Jacobian row varies in 1-norm by at most curvature*h.
struct Search {
    std::array<Circle, 3> circles;
    Triple target, curvature, roundoff;
    std::array<Isolation, 16> isolated;
    ClosureRoots roots;
    int budget = 100000;

    bool visit(Triple mid, double h, int depth = 0) {
        if (--budget < 0 || depth > 64 || h < 1e-12)
            return false;
        std::array<Vec3, 3> p, v;
        for (int i = 0; i < 3; ++i) {
            const auto& c = circles[i];
            double a = std::cos(mid[i]), b = std::sin(mid[i]);
            p[i] = c.center + c.e * a + c.f * b;
            v[i] = c.f * a - c.e * b;
        }
        Triple value;
        std::array<Vec3, 3> jac{};
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3;
            auto d = p[i] - p[j];
            value[i] = 0.5 * (d.norm_squared() - target[i]);
            jac[i][i] = d.dot(v[i]);
            jac[i][j] = -d.dot(v[j]);
            if (std::abs(value[i])
                > roundoff[i]
                      + h
                            * (std::abs(jac[i][i]) + std::abs(jac[i][j])
                               + 0.5 * h * curvature[i]))
                return true;
        }
        // Precondition the interval Newton map by the midpoint inverse.
        // Test on a larger cube too, so a root on a subdivision face can
        // be isolated by either child, including at the periodic seam.
        const auto first = jac[1].cross(jac[2]);
        double det = jac[0].dot(first);
        if (std::abs(det) > 1e-25) {
            std::array<Vec3, 3> adj{first, jac[2].cross(jac[0]),
                                    jac[0].cross(jac[1])};
            Triple next;
            double displacement = 0, lipschitz = 0, uncertainty = 0, defect = 0;
            for (int i = 0; i < 3; ++i) {
                double step = 0, error = 0, bound = 0;
                // Include the linear remainder I - A J as well as the
                // quadratic Taylor bound for a rounded preconditioner A.
                Vec3 row = Vec3::zeros();
                row[i] = 1;
                for (int j = 0; j < 3; ++j) {
                    double a = adj[j][i] / det;
                    row = row - jac[j] * a;
                    step += a * value[j];
                    bound += std::abs(a) * curvature[j];
                    error += std::abs(a) * roundoff[j];
                }
                double residual =
                    std::abs(row[0]) + std::abs(row[1]) + std::abs(row[2]);
                defect = std::max(defect, residual);
                if (std::abs(step)
                    > h * (1 + residual) + error + 0.5 * bound * h * h)
                    return true;
                uncertainty = std::max(uncertainty, error);
                next[i] = mid[i] - step;
                displacement = std::max(displacement, std::abs(step) + error);
                lipschitz = std::max(lipschitz, bound);
            }
            double radius = std::max(h, 1.25 * displacement);
            if (defect < 0.01 && lipschitz * radius < 0.35
                && displacement < 0.81 * radius) {
                // The map is a contraction into this cube. Its Taylor
                // remainder encloses the only root in the next cube.
                double smaller = 0.5 * lipschitz * radius * radius
                                 + defect * radius + uncertainty;
                if (smaller > 2 * uncertainty)
                    return visit(next, std::max(1e-10, smaller), depth + 1);
                return record(next, radius - displacement, smaller);
            }
        }
        for (int mask = 0; mask < 8; ++mask) {
            auto child = mid;
            for (int i = 0; i < 3; ++i)
                child[i] += mask & (1 << i) ? h / 2 : -h / 2;
            if (!visit(child, h / 2, depth + 1))
                return false;
        }
        return true;
    }

    bool record(Triple angle, double radius, double error) {
        for (int k = 0; k < roots.count; ++k) {
            double distance = 0;
            for (int i = 0; i < 3; ++i)
                distance = std::max(
                    distance,
                    std::abs(std::remainder(angle[i] - isolated[k].angle[i],
                                            2 * std::numbers::pi)));
            if (distance + error < isolated[k].radius
                || distance + isolated[k].error < radius)
                return true;
            if (distance <= error + isolated[k].error)
                return false;
        }
        if (roots.count == 16)
            return false;
        isolated[roots.count] = {angle, radius, error};
        auto& result = roots.points[roots.count++];
        for (int i = 0; i < 3; ++i) {
            auto& c = circles[i];
            result[i] =
                c.center + c.e * std::cos(angle[i]) + c.f * std::sin(angle[i]);
        }
        return true;
    }
};
} // namespace

ClosureRoots closure_roots(std::span<const Vec3> original, Vec3 driven) {
    if (original.size() != 6 && original.size() != 8)
        return {};
    double scale = (original[1] - original[0]).norm();
    if (!(scale > 0))
        return {};
    std::array<Vec3, 8> p;
    for (std::size_t i = 0; i < original.size(); ++i)
        p[i] = (original[i] - original[1]) / scale;
    Vec3 start = (driven - original[1]) / scale;
    if (original.size() == 6) {
        // Resolve the two dot products in an orthonormal basis of the
        // driver and outgoing directions. The remaining sign is free.
        auto u = start.normalized(), w = (p[4] - p[3]).normalized();
        auto n = u.cross(w);
        if (!(n.norm() > 1e-10))
            return {};
        n = n.normalized();
        auto b = p[3] - p[2];
        const auto old_axis = p[2].normalized();
        const auto old_normal = old_axis.cross(w);
        if (!(old_normal.norm() > 1e-10))
            return {};
        double x = b.dot(old_axis);
        auto v = n.cross(u);
        double y = (b.dot(w) - x * u.dot(w)) / u.cross(w).norm();
        // x is fixed. Difference the two in-plane projections before
        // squaring to avoid losing the small normal near tangency.
        double old_y = (b.dot(w) - x * old_axis.dot(w)) / old_normal.norm();
        double old_z = b.dot(old_normal.normalized());
        double z2 = old_z * old_z + (old_y - y) * (old_y + y);
        ClosureRoots result;
        if (!(std::abs(z2) > 1e-13 * b.norm_squared()))
            return {};
        result.resolved = true;
        if (z2 < 0)
            return result;
        for (int sign : {-1, 1}) {
            Vec3 shift = driven - original[3]
                         + (u * x + v * y + n * (sign * std::sqrt(z2))) * scale;
            auto& root = result.points[result.count++];
            for (int i = 0; i < 3; ++i)
                root[i] = original[3 + i] + shift;
        }
        return result;
    }

    Search search{};
    const Vec3 left[] = {p[1], start, p[6]}, right[] = {start, p[6], p[7]};
    const int a[] = {1, 2, 6}, b[] = {2, 6, 7};
    for (int i = 0; i < 3; ++i) {
        auto axis = right[i] - left[i];
        double length = axis.norm();
        if (!(length > 1e-12))
            return {};
        axis = axis / length;
        double r2 = (p[i + 3] - p[a[i]]).norm_squared();
        double s2 = (p[i + 3] - p[b[i]]).norm_squared();
        double offset = (length * length + r2 - s2) / (2 * length);
        double height = r2 - offset * offset;
        if (height < -1e-13 * r2)
            return {.resolved = true};
        if (!(height > 1e-13 * r2))
            return {};
        auto e = axis.cross(std::abs(axis.x()) < 0.8 ? Vec3::unit_x()
                                                     : Vec3::unit_y())
                     .normalized();
        double r = std::sqrt(height);
        search.circles[i] = {left[i] + axis * offset, e * r, axis.cross(e) * r,
                             r};
    }
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        auto& c = search.circles[i];
        auto& d = search.circles[j];
        double delta = (c.center - d.center).norm();
        search.target[i] = (p[i + 3] - p[j + 3]).norm_squared();
        search.curvature[i] =
            ((c.radius + d.radius) * delta + 4 * c.radius * d.radius)
            * (1 + 1e-13);
        // Inflate outward for dot products, trig evaluation and midpoint rounding.
        double size =
            1 + c.center.norm() + d.center.norm() + c.radius + d.radius;
        search.roundoff[i] = 2e-14 * (size * size + search.target[i]);
    }
    if (!search.visit({}, std::numbers::pi))
        return {};
    for (int k = 0; k < search.roots.count; ++k)
        for (auto& x : search.roots.points[k])
            x = original[1] + x * scale;
    search.roots.resolved = true;
    return search.roots;
}
} // namespace ATV::cpu::mc::internal
