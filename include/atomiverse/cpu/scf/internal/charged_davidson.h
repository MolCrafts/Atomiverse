#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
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
        if (!orthogonalize(x, vectors_))
            return;
        images_.push_back(apply_(x));
        vectors_.push_back(std::move(x));
    }
    /// @brief Keep neighbouring Ritz vectors and their images across restarts.
    /// Orthonormalize the nonorthogonal right eigenvectors in the smaller
    /// coefficient space. Linearity gives J(VQ) = (JV)Q without new images.
    void restart(const linalg::RealMatrix& coefficients, const std::vector<int>& order, int count)
    {
        const int m = size();
        linalg::RealMatrix rotation = xt::zeros<double>({m, count});
        std::vector<Vector> columns;
        std::vector<Vector> retained;
        std::vector<Vector> products;
        for (int col = 0; col < count; ++col)
        {
            Vector x(m);
            for (int i = 0; i < m; ++i)
                x[i] = coefficients(i, order[col]);
            if (!orthogonalize(x, columns))
                continue;
            const int index = static_cast<int>(columns.size());
            for (int i = 0; i < m; ++i)
                rotation(i, index) = x[i];
            columns.push_back(std::move(x));
            auto [vector, image] = combine(rotation, index);
            retained.push_back(std::move(vector));
            products.push_back(std::move(image));
        }
        vectors_ = std::move(retained);
        images_ = std::move(products);
        cached_ = 0;
    }
    [[nodiscard]] int size() const { return static_cast<int>(vectors_.size()); }
    /// @brief The vector with the given column of coefficients, and its image.
    [[nodiscard]] std::pair<Vector, Vector> combine(const linalg::RealMatrix& coefficients, int column) const
    {
        Vector x(vectors_.front().size());
        Vector image(x.size());
        for (int j = 0; j < size(); ++j)
        {
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                x[i] += coefficients(j, column) * vectors_[j][i];
                image[i] += coefficients(j, column) * images_[j][i];
            }
        }
        return {std::move(x), std::move(image)};
    }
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
    static bool orthogonalize(Vector& x, const std::vector<Vector>& columns)
    {
        for (int pass = 0; pass < 2; ++pass)
        {
            for (const auto& col : columns)
            {
                const double scale = dot(x, col);
                for (std::size_t i = 0; i < x.size(); ++i)
                    x[i] -= scale * col[i];
            }
        }
        const double norm = std::sqrt(dot(x, x));
        if (norm < 1e-12)
            return false;
        for (auto& value : x)
            value /= norm;
        return true;
    }

    Action& apply_;
    std::vector<Vector> vectors_, images_;
    int cached_ = 0;
};

/// @brief image - value x, in place.
inline void subtract_scaled(std::vector<double>& image, double value, const std::vector<double>& x)
{
    for (std::size_t i = 0; i < x.size(); ++i)
        image[i] -= value * x[i];
}

/// @brief Divide a residual by value - D, except where the gap vanishes.
inline void precondition(std::vector<double>& residual, double value, const std::vector<double>& diagonal)
{
    for (std::size_t i = 0; i < residual.size(); ++i)
    {
        const double delta = value - diagonal[i];
        if (std::abs(delta) > 1e-10)
            residual[i] /= delta;
    }
}

// Block Davidson with cached images. Both borders are independent for J != J^T.
template <class Result, class Action>
Result charged_davidson(const std::vector<double>& diagonal, int roots, Action apply)
{
    using Vector = std::vector<double>;
    const int n = static_cast<int>(diagonal.size());
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid EOM root count");
    const int limit = static_cast<int>(std::min<long long>(n, std::max(80LL, 8LL * roots)));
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
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "EOM");
        std::vector<int> real;
        for (int k = 0; k < m; ++k)
        {
            if (wi(k) == 0)
                real.push_back(k);
        }
        std::ranges::sort(real, [&](int i, int j) { return wr(i) < wr(j); });
        if (static_cast<int>(real.size()) < roots)
            throw std::runtime_error("Insufficient real EOM roots");
        Result result;
        std::vector<Vector> corrections;
        for (int r = 0; r < roots; ++r)
        {
            const int k = real[r];
            auto [x, res] = basis.combine(right, k);
            subtract_scaled(res, wr(k), x);
            double norm = std::sqrt(dot(res, res));
            if (norm <= 1e-9)
            {
                double length = std::sqrt(dot(x, x));
                for (auto& value : x)
                    value /= length;
                res = apply(x);
                subtract_scaled(res, wr(k), x);
                norm = std::sqrt(dot(res, res));
            }
            if (!std::isfinite(norm))
                throw std::runtime_error("Nonfinite EOM residual");
            result.energy_ev.push_back(wr(k) * units::kHartreeInEv);
            result.residual_norm_ha.push_back(norm);
            if (norm > 1e-9)
            {
                precondition(res, wr(k), diagonal);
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
            // Dropping close neighbours can repeatedly interchange the
            // target roots after a restart in a dense excitation band.
            basis.restart(right, real, std::min(guesses, static_cast<int>(real.size())));
        }
        const int before = basis.size();
        for (auto& x : corrections)
            basis.append(std::move(x));
        if (basis.size() == before)
            break;
    }
    throw std::runtime_error("EOM right residual did not converge");
}
} // namespace ATV::cpu::scf::internal
