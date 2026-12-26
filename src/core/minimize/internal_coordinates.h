#pragma once

#include "../bias/geometry.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace ATV::minimizer::internal {

struct Primitive {
    int count;
    std::array<int, 4> atom;
    double gradient[4][3]{};

    // The angular metric length is one run length unit per radian.
    template <int N, class Image>
    bool evaluate(const double* x, Image image, double& value) {
        double r[N][3];
        for (int i = 0; i < N; ++i)
            std::copy_n(x + 3 * atom[i], 3, r[i]);
        bias::internal::Geometry g{};
        if (!bias::internal::evaluate(r, image, true, g)
            || !std::isfinite(g.value) || (N == 3 && std::sin(g.value) < 1e-12))
            return false;
        value = g.value;
        for (int i = 0; i < N; ++i)
            std::copy_n(g.gradient[i], 3, gradient[i]);
        return true;
    }

    double residual(double delta) const {
        return count == 4 ? std::atan2(std::sin(delta), std::cos(delta))
                          : delta;
    }
};

using Vector = std::vector<double>;

inline double norm(std::span<const double> x) {
    double scale = 0, sum = 0;
    for (double v : x) {
        double a = std::abs(v);
        if (!std::isfinite(a))
            return a;
        if (a > scale) {
            double t = scale / a;
            sum = 1 + sum * t * t;
            scale = a;
        } else if (a > 0) {
            double t = a / scale;
            sum += t * t;
        }
    }
    return scale * std::sqrt(sum);
}

// One connected component. Fixed atoms have empty incidence and zero columns.
class WilsonMatrix {
    struct Entry {
        int row, leg;
    };
    std::vector<std::vector<Entry>> incidence_;
    Vector u_, v_, w_, temp_, residual_, normal_;
    double scale_ = 0;

  public:
    std::vector<Primitive> rows;
    std::int64_t iterations = 0;

    void prepare(std::span<const int> fixed) {
        incidence_.assign(fixed.size(), {});
        for (int i = 0; i < int(rows.size()); ++i)
            for (int j = 0; j < rows[i].count; ++j) {
                int a = rows[i].atom[j];
                if (!fixed[a])
                    incidence_[a].push_back({i, j});
            }
        auto size = std::max(rows.size(), 3 * fixed.size());
        for (auto* v : {&u_, &v_, &w_, &temp_, &residual_, &normal_})
            v->resize(size);
    }

    template <class Image>
    bool update(const Vector& x, Image image, Vector& q) {
        scale_ = 0;
        for (int i = 0; i < int(rows.size()); ++i) {
            auto& row = rows[i];
            bool valid = row.count == 2 ? row.evaluate<2>(x.data(), image, q[i])
                         : row.count == 3
                             ? row.evaluate<3>(x.data(), image, q[i])
                             : row.evaluate<4>(x.data(), image, q[i]);
            if (!valid)
                return false;
            double sum = 0;
            for (int j = 0; j < row.count; ++j) {
                auto& g = row.gradient[j];
                if (incidence_[row.atom[j]].empty())
                    std::fill_n(g, 3, 0.);
                sum += bias::internal::dot(g, g);
            }
            if (!std::isfinite(sum))
                return false;
            scale_ = std::max(scale_, std::sqrt(sum));
        }
        return true;
    }

    void apply(bool transpose, std::span<const double> x,
               std::span<double> y) const {
        std::fill(y.begin(), y.end(), 0.);
        if (transpose) {
            for (size_t a = 0; a < incidence_.size(); ++a)
                for (auto [i, j] : incidence_[a])
                    for (int d = 0; d < 3; ++d)
                        y[3 * a + d] += rows[i].gradient[j][d] * x[i];
        } else {
            for (size_t i = 0; i < rows.size(); ++i)
                for (int j = 0; j < rows[i].count; ++j)
                    y[i] += bias::internal::dot(rows[i].gradient[j],
                                                x.data() + 3 * rows[i].atom[j]);
        }
    }

    // Paige & Saunders LSQR. Starting at zero keeps x in range(A^T).
    // Explicit stationarity also handles incompatible right-hand sides.
    bool solve(bool transpose, const Vector& b, Vector& x) {
        std::fill(x.begin(), x.end(), 0.);
        auto u = std::span(u_).first(b.size()),
             v = std::span(v_).first(x.size());
        auto w = std::span(w_).first(x.size());
        auto r = std::span(residual_).first(b.size()),
             normal = std::span(normal_).first(x.size());
        double beta = norm(b);
        if (!std::isfinite(beta))
            return false;
        if (beta == 0 || scale_ == 0)
            return true;
        const double cutoff = 1e-12 * scale_, tolerance = cutoff * beta;
        for (size_t i = 0; i < u.size(); ++i)
            u[i] = b[i] / beta;
        apply(!transpose, u, v);
        double alpha = norm(v);
        if (alpha <= cutoff)
            return true;
        for (size_t i = 0; i < v.size(); ++i)
            w[i] = v[i] /= alpha;
        double phi = beta, rho = alpha;
        for (int k = 0; k < 256; ++k) {
            ++iterations;
            auto advance = [&](bool t, auto from, auto to, double a) {
                auto tmp = std::span(temp_).first(to.size());
                apply(t, from, tmp);
                for (size_t i = 0; i < to.size(); ++i)
                    to[i] = tmp[i] - a * to[i];
                double length = norm(to);
                if (length > 0)
                    for (double& z : to)
                        z /= length;
                return length;
            };
            beta = advance(transpose, v, u, alpha);
            alpha = advance(!transpose, u, v, beta);
            double h = std::hypot(rho, beta);
            if (!(h > cutoff))
                return false;
            double c = rho / h, s = beta / h;
            rho = -c * alpha;
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] += c * phi / h * w[i];
                w[i] = v[i] - s * alpha / h * w[i];
            }
            phi *= s;
            apply(transpose, x, r);
            for (size_t i = 0; i < r.size(); ++i)
                r[i] -= b[i];
            apply(!transpose, r, normal);
            if (norm(normal) <= tolerance)
                return true;
        }
        return false;
    }
};
} // namespace ATV::minimizer::internal
