#pragma once

#include "../bias/geometry.h"
#include "wilson_fragments.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ATV::minimizer::internal
{

struct Primitive
{
    int count = 0;
    std::array<int, 4> atom{};
    double gradient[4][3]{};

    // The angular metric length is one run length unit per radian.
    template <int N, class Image>
    bool evaluate(const double* x, Image image, double& value)
    {
        double r[N][3];
        for (int i = 0; i < N; ++i)
            std::copy_n(x + std::ptrdiff_t{3} * atom[i], 3, r[i]);
        bias::internal::Geometry g{};
        if (!bias::internal::evaluate(r, image, true, g) || !std::isfinite(g.value) ||
            (N == 3 && std::sin(g.value) < 1e-12))
            return false;
        value = g.value;
        for (int i = 0; i < N; ++i)
            std::copy_n(g.gradient[i], 3, gradient[i]);
        return true;
    }

    [[nodiscard]] double residual(double delta) const
    {
        return count == 4 ? std::atan2(std::sin(delta), std::cos(delta)) : delta;
    }
};

using Vector = std::vector<double>;

inline double norm(std::span<const double> x)
{
    // Use scaled accumulation when squares overflow or lose precision.
    const double squared = std::inner_product(x.begin(), x.end(), x.begin(), 0.);
    if (std::isnormal(squared))
        return std::sqrt(squared);
    double scale = 0;
    double sum = 0;
    for (double v : x)
    {
        double a = std::abs(v);
        if (!std::isfinite(a))
            return a;
        if (a > scale)
        {
            double t = scale / a;
            sum = 1 + sum * t * t;
            scale = a;
        }
        else if (a > 0)
        {
            double t = a / scale;
            sum += t * t;
        }
    }
    return scale * std::sqrt(sum);
}

// One connected component. Fixed atoms have empty incidence and zero columns.
class WilsonMatrix
{
    struct Entry
    {
        int row, leg;
    };
    std::vector<size_t> offsets_;
    std::vector<Entry> incidence_;
    Vector workspace_;
    double scale_ = 0;
    Vector band_, null_;
    size_t width_ = 0;
    bool factored_ = false;

    // Upper Cholesky factor, with reciprocal diagonal. A single missing
    // pivot can represent free rotation around the line of fixed atoms.
    void backsolve(std::span<double> y) const
    {
        for (size_t i = y.size(); i-- > 0;)
        {
            const double* row = band_.data() + i * width_;
            for (size_t j = 1; j < std::min(width_, y.size() - i); ++j)
                y[i] -= row[j] * y[i + j];
            y[i] *= row[0];
        }
    }

    // Upper band of B^T B.
    void assemble()
    {
        std::ranges::fill(band_, 0.);
        for (const auto& row : rows_)
        {
            for (int a = 0; a < row.count; ++a)
            {
                for (int b = 0; b < row.count; ++b)
                {
                    if (row.atom[b] < row.atom[a])
                        continue;
                    // Each atom pair contributes a 3x3 outer product. In band
                    // storage successive Cartesian rows start width_ - 1 apart.
                    const size_t i = size_t{3} * row.atom[a];
                    const size_t j = size_t{3} * row.atom[b];
                    double* block = band_.data() + i * width_ + (j - i);
                    const auto& left = row.gradient[a];
                    const auto& right = row.gradient[b];
                    const size_t stride = width_ - 1;
                    if (i == j)
                    {
                        for (int d = 0; d < 3; ++d)
                        {
                            for (int e = d; e < 3; ++e)
                                block[d * stride + e] += left[d] * right[e];
                        }
                    }
                    else
                    {
                        for (int d = 0; d < 3; ++d)
                        {
                            for (int e = 0; e < 3; ++e)
                                block[d * stride + e] += left[d] * right[e];
                        }
                    }
                }
            }
        }
    }

    bool factor(double cutoff, std::span<double> check)
    {
        const size_t n = null_.size();
        assemble();
        size_t missing = n;
        for (size_t i = 0; i < n; ++i)
        {
            double* row = band_.data() + i * width_;
            if (offsets_[i / 3] == offsets_[i / 3 + 1])
            {
                row[0] = 1;
                continue;
            }
            size_t end = std::min(width_, n - i);
            if (!(row[0] > cutoff * scale_))
            {
                if (missing != n)
                    return false;
                missing = i;
                std::fill_n(row, end, 0.);
                row[0] = 1;
                continue;
            }
            row[0] = 1 / std::sqrt(row[0]);
            for (size_t j = 1; j < end; ++j)
                row[j] *= row[0];
            for (size_t j = 1; j < end; ++j)
            {
                double* next = row + j * width_;
                for (size_t k = j; k < end; ++k)
                    next[k - j] -= row[j] * row[k];
            }
        }
        std::ranges::fill(null_, 0.);
        if (missing != n)
        {
            null_[missing] = 1;
            backsolve(null_);
            double length = norm(null_);
            for (double& z : null_)
                z /= length;
            apply(false, null_, check);
            if (!(norm(check) <= cutoff))
                return false;
            band_[missing * width_] = 0;
        }
        return true;
    }

    std::vector<Primitive> rows_;
    std::int64_t iterations_ = 0;

  public:
    [[nodiscard]] const std::vector<Primitive>& rows() const { return rows_; }
    /// LSQR iterations of all solves.
    [[nodiscard]] std::int64_t iterations() const { return iterations_; }

    void prepare(std::vector<Primitive> rows, std::span<const int> fixed)
    {
        rows_ = std::move(rows);
        offsets_.assign(fixed.size() + 1, 0);
        for (const auto& row : rows_)
        {
            for (int j = 0; j < row.count; ++j)
            {
                if (!fixed[row.atom[j]])
                    ++offsets_[row.atom[j] + 1];
            }
        }
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
        incidence_.resize(offsets_.back());
        auto next = offsets_;
        for (int i = 0; i < static_cast<int>(rows_.size()); ++i)
        {
            for (int j = 0; j < rows_[i].count; ++j)
            {
                int a = rows_[i].atom[j];
                if (!fixed[a])
                    incidence_[next[a]++] = {i, j};
            }
        }
        // Keep storage linear and avoid factoring structurally deficient systems.
        size_t mobile = 0;
        for (size_t a = 0; a < fixed.size(); ++a)
        {
            if (offsets_[a] != offsets_[a + 1])
                mobile += 3;
        }
        width_ = 0;
        if (rows_.size() + 1 >= mobile && mobile > 0)
        {
            for (const auto& row : rows_)
            {
                auto [lo, hi] = std::minmax_element(row.atom.begin(), row.atom.begin() + row.count);
                width_ = std::max(width_, static_cast<size_t>(3 * (*hi - *lo + 1)));
            }
            // Bound triangular storage by the sparse incidence storage budget.
            if (width_ * fixed.size() > 3 * incidence_.size())
                width_ = 0;
        }
        band_.resize(width_ * 3 * fixed.size());
        null_.resize(width_ ? 3 * fixed.size() : 0);
        workspace_.resize(wilson_workspace(3 * fixed.size(), rows_.size()));
    }

    template <class Image>
    bool update(const Vector& x, Image image, Vector& q)
    {
        factored_ = false;
        scale_ = 0;
        for (int i = 0; i < static_cast<int>(rows_.size()); ++i)
        {
            auto& row = rows_[i];
            bool valid = row.count == 2   ? row.evaluate<2>(x.data(), image, q[i])
                         : row.count == 3 ? row.evaluate<3>(x.data(), image, q[i])
                                          : row.evaluate<4>(x.data(), image, q[i]);
            if (!valid)
                return false;
            double sum = 0;
            for (int j = 0; j < row.count; ++j)
            {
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
    void apply(bool transpose, std::span<const double> x, std::span<double> y, std::span<const double> previous = {},
               double coefficient = 0) const
    {
        auto store = [&](size_t i, double sum) { y[i] = previous.empty() ? sum : sum - coefficient * previous[i]; };
        if (transpose)
        {
            for (size_t a = 0; a + 1 < offsets_.size(); ++a)
            {
                double sum[3]{};
                for (size_t k = offsets_[a]; k < offsets_[a + 1]; ++k)
                {
                    auto [i, j] = incidence_[k];
                    for (int d = 0; d < 3; ++d)
                        sum[d] += rows_[i].gradient[j][d] * x[i];
                }
                for (int d = 0; d < 3; ++d)
                    store(3 * a + d, sum[d]);
            }
        }
        else
        {
            for (size_t i = 0; i < rows_.size(); ++i)
            {
                double sum = 0;
                for (int j = 0; j < rows_[i].count; ++j)
                    sum += bias::internal::dot(rows_[i].gradient[j], x.data() + size_t{3} * rows_[i].atom[j]);
                store(i, sum);
            }
        }
    }

    // Paige & Saunders LSQR. Starting at zero keeps x in range(A^T).
    // Explicit stationarity also handles incompatible right-hand sides.
    bool solve(bool transpose, const Vector& b, Vector& x)
    {
        std::ranges::fill(x, 0.);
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
        const double cutoff = 1e-12 * scale_;
        const double tolerance = cutoff * beta;
        if (width_ && (factored_ || factor(cutoff, transpose ? v : u)))
        {
            factored_ = true;
            auto y = transpose ? u : v;
            if (transpose)
            {
                double projection = std::inner_product(b.begin(), b.end(), null_.begin(), 0.);
                for (size_t i = 0; i < b.size(); ++i)
                    y[i] = b[i] - projection * null_[i];
            }
            else
            {
                apply(true, b, y);
            }
            for (size_t i = 0; i < y.size(); ++i)
            {
                const double* row = band_.data() + i * width_;
                y[i] *= row[0];
                for (size_t j = 1; j < std::min(width_, y.size() - i); ++j)
                    y[i + j] -= row[j] * y[i];
            }
            backsolve(y);
            if (transpose)
            {
                apply(false, y, x);
            }
            else
            {
                double projection = std::inner_product(y.begin(), y.end(), null_.begin(), 0.);
                for (size_t i = 0; i < x.size(); ++i)
                    x[i] = y[i] - projection * null_[i];
            }
            apply(transpose, x, r, b, 1);
            apply(!transpose, r, normal);
            if (norm(normal) <= tolerance)
                return true;
            std::ranges::fill(x, 0.);
        }
        for (size_t i = 0; i < u.size(); ++i)
            u[i] = b[i] / beta;
        apply(!transpose, u, v);
        double alpha = norm(v);
        if (alpha <= cutoff)
            return true;
        for (size_t i = 0; i < v.size(); ++i)
            w[i] = v[i] /= alpha;
        double phi = beta;
        double rho = alpha;
        constexpr int limit = 256;
        for (int k = 0; k < limit; ++k)
        {
            ++iterations_;
            auto advance = [&](bool t, auto from, auto to, double a) {
                apply(t, from, to, to, a);
                double length = norm(to);
                if (length > 0)
                {
                    for (double& z : to)
                        z /= length;
                }
                return length;
            };
            beta = advance(transpose, v, u, alpha);
            alpha = advance(!transpose, u, v, beta);
            double h = std::hypot(rho, beta);
            if (!(h > cutoff))
                return false;
            double c = rho / h;
            double s = beta / h;
            rho = -c * alpha;
            for (size_t i = 0; i < x.size(); ++i)
            {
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
