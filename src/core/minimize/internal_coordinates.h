#pragma once

#include "../bias/geometry.h"
#include "wilson_fragments.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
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
    // Use scaled accumulation when squares overflow or lose precision.
    const double squared =
        std::inner_product(x.begin(), x.end(), x.begin(), 0.);
    if (std::isnormal(squared))
        return std::sqrt(squared);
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
    std::vector<size_t> offsets_;
    std::vector<Entry> incidence_;
    Vector workspace_;
    double scale_ = 0;

  public:
    std::vector<Primitive> rows;
    std::int64_t iterations = 0;

    void prepare(std::span<const int> fixed) {
        offsets_.assign(fixed.size() + 1, 0);
        for (const auto& row : rows)
            for (int j = 0; j < row.count; ++j)
                if (!fixed[row.atom[j]])
                    ++offsets_[row.atom[j] + 1];
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
        incidence_.resize(offsets_.back());
        auto next = offsets_;
        for (int i = 0; i < int(rows.size()); ++i)
            for (int j = 0; j < rows[i].count; ++j) {
                int a = rows[i].atom[j];
                if (!fixed[a])
                    incidence_[next[a]++] = {i, j};
            }
        workspace_.resize(wilson_workspace(3 * fixed.size(), rows.size()));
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
                if (offsets_[row.atom[j]] == offsets_[row.atom[j] + 1])
                    std::fill_n(g, 3, 0.);
                sum += bias::internal::dot(g, g);
            }
            if (!std::isfinite(sum))
                return false;
            scale_ = std::max(scale_, std::sqrt(sum));
        }
        return true;
    }

    // y = A x - coefficient * previous. Only previous may alias y.
    void apply(bool transpose, std::span<const double> x, std::span<double> y,
               std::span<const double> previous = {},
               double coefficient = 0) const {
        auto store = [&](size_t i, double sum) {
            y[i] = previous.empty() ? sum : sum - coefficient * previous[i];
        };
        if (transpose) {
            for (size_t a = 0; a + 1 < offsets_.size(); ++a) {
                double sum[3]{};
                for (size_t k = offsets_[a]; k < offsets_[a + 1]; ++k) {
                    auto [i, j] = incidence_[k];
                    for (int d = 0; d < 3; ++d)
                        sum[d] += rows[i].gradient[j][d] * x[i];
                }
                for (int d = 0; d < 3; ++d)
                    store(3 * a + d, sum[d]);
            }
        } else {
            for (size_t i = 0; i < rows.size(); ++i) {
                double sum = 0;
                for (int j = 0; j < rows[i].count; ++j)
                    sum += bias::internal::dot(rows[i].gradient[j],
                                               x.data() + 3 * rows[i].atom[j]);
                store(i, sum);
            }
        }
    }

    // Paige & Saunders LSQR. Starting at zero keeps x in range(A^T).
    // Explicit stationarity also handles incompatible right-hand sides.
    bool solve(bool transpose, const Vector& b, Vector& x) {
        std::fill(x.begin(), x.end(), 0.);
        auto scratch = std::span(workspace_);
        auto u = scratch.first(b.size());
        auto r = scratch.subspan(b.size(), b.size());
        scratch = scratch.subspan(2 * b.size());
        auto v = scratch.first(x.size());
        auto w = scratch.subspan(x.size(), x.size());
        auto normal = scratch.subspan(2 * x.size(), x.size());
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
        constexpr int limit = 256;
        for (int k = 0; k < limit; ++k) {
            ++iterations;
            auto advance = [&](bool t, auto from, auto to, double a) {
                apply(t, from, to, to, a);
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
            // LSQR estimates ||A^T r|| as alpha * |c * phi|. Only the
            // explicit residual below can accept a solve. Always check the
            // last iterate, including when the recurrence loses accuracy.
            if (k + 1 < limit && alpha * std::abs(c * phi) > tolerance)
                continue;
            apply(transpose, x, r, b, 1);
            apply(!transpose, r, normal);
            if (norm(normal) <= tolerance)
                return true;
        }
        return false;
    }
};
} // namespace ATV::minimizer::internal
