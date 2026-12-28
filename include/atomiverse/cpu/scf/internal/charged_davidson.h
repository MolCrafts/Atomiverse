#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
namespace ATV::cpu::scf::internal
{
/// @brief Orthonormal Davidson basis with the image of each vector under one operator.
template <class Action>
class DavidsonBasis
{
  public:
    using Vector = std::vector<double>;
    explicit DavidsonBasis(Action& apply) : apply_(apply) {}
    static double dot(const Vector& x, const Vector& y)
    {
        return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
    }
    /// @brief Orthonormalize x and add it, unless it is linearly dependent.
    void append(Vector x)
    {
        for (int pass = 0; pass < 2; ++pass)
        {
            for (const auto& col : vectors_)
            {
                const double scale = dot(x, col);
                for (std::size_t i = 0; i < x.size(); ++i)
                    x[i] -= scale * col[i];
            }
        }
        const double norm = std::sqrt(dot(x, x));
        if (norm < 1e-12)
            return;
        for (auto& value : x)
            value /= norm;
        images_.push_back(apply_(x));
        vectors_.push_back(std::move(x));
    }
    void clear()
    {
        vectors_.clear();
        images_.clear();
        cached_ = 0;
    }
    [[nodiscard]] int size() const { return static_cast<int>(vectors_.size()); }
    [[nodiscard]] const Vector& vector(int i) const { return vectors_[i]; }
    [[nodiscard]] const Vector& image(int i) const { return images_[i]; }
    /// @brief The operator in this basis. Only new rows and columns are computed.
    /// @param store Square buffer that holds them, at least `size()` wide.
    linalg::RealMatrix project(linalg::RealMatrix& store)
    {
        const int m = size();
        linalg::RealMatrix matrix = xt::zeros<double>({m, m});
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < m; ++j)
            {
                if (i >= cached_ || j >= cached_)
                    store(i, j) = dot(vectors_[i], images_[j]);
                matrix(i, j) = store(i, j);
            }
        }
        cached_ = m;
        return matrix;
    }

  private:
    Action& apply_;
    std::vector<Vector> vectors_, images_;
    int cached_ = 0;
};

// Block Davidson with cached images. Both borders are independent for J != J^T.
template <class Result, class Action>
Result charged_davidson(const std::vector<double>& diagonal, int roots, Action apply)
{
    using Vector = std::vector<double>;
    const int n = static_cast<int>(diagonal.size());
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid charged EOM root count");
    const int limit = static_cast<int>(std::min<long long>(n, std::max(48LL, 8LL * roots)));
    DavidsonBasis<Action> basis(apply);
    constexpr auto dot = DavidsonBasis<Action>::dot;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    const int guesses = n <= limit ? n : static_cast<int>(std::min<long long>(limit / 2, 2LL * roots + 8));
    for (int k = 0; k < guesses; ++k)
    {
        Vector x(n);
        x[order[k]] = 1;
        basis.append(std::move(x));
    }
    linalg::RealMatrix projected = xt::zeros<double>({limit, limit});
    for (int step = 0; step < 150; ++step)
    {
        const int m = basis.size();
        const linalg::RealMatrix matrix = basis.project(projected);
        linalg::RealMatrix right;
        linalg::RealVector wr;
        linalg::RealVector wi;
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "charged EOM");
        std::vector<int> real;
        for (int k = 0; k < m; ++k)
        {
            if (wi(k) == 0)
                real.push_back(k);
        }
        std::ranges::sort(real, [&](int i, int j) { return wr(i) < wr(j); });
        if (static_cast<int>(real.size()) < roots)
            throw std::runtime_error("Insufficient real charged EOM roots");
        Result result;
        std::vector<Vector> keep;
        std::vector<Vector> corrections;
        for (int r = 0; r < roots; ++r)
        {
            int k = real[r];
            Vector x(n);
            Vector res(n);
            for (int j = 0; j < m; ++j)
            {
                const Vector& vector = basis.vector(j);
                const Vector& image = basis.image(j);
                for (int i = 0; i < n; ++i)
                {
                    x[i] += right(j, k) * vector[i];
                    res[i] += right(j, k) * image[i];
                }
            }
            for (int i = 0; i < n; ++i)
                res[i] -= wr(k) * x[i];
            double norm = std::sqrt(dot(res, res));
            if (norm <= 1e-9)
            {
                double length = std::sqrt(dot(x, x));
                for (auto& value : x)
                    value /= length;
                res = apply(x);
                for (int i = 0; i < n; ++i)
                    res[i] -= wr(k) * x[i];
                norm = std::sqrt(dot(res, res));
            }
            if (!std::isfinite(norm))
                throw std::runtime_error("Nonfinite charged EOM residual");
            result.energy_ev.push_back(wr(k) * units::kHartreeInEv);
            result.residual_norm_ha.push_back(norm);
            keep.push_back(std::move(x));
            if (norm > 1e-9)
            {
                for (int i = 0; i < n; ++i)
                {
                    double delta = wr(k) - diagonal[i];
                    if (std::abs(delta) > 1e-10)
                        res[i] /= delta;
                }
                corrections.push_back(std::move(res));
            }
        }
        if (corrections.empty())
        {
            result.converged = true;
            return result;
        }
        if (m == n)
            break;
        if (m + corrections.size() > static_cast<size_t>(limit))
        {
            basis.clear();
            for (auto& x : keep)
                basis.append(std::move(x));
        }
        const int before = basis.size();
        for (auto& x : corrections)
            basis.append(std::move(x));
        if (basis.size() == before)
            break;
    }
    throw std::runtime_error("charged EOM right residual did not converge");
}
} // namespace ATV::cpu::scf::internal
