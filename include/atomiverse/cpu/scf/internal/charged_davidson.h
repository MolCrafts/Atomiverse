#pragma once
#include "atomiverse/core/random.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <xtensor/views/xview.hpp>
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
    // Probe the complement with a reproducible block Krylov space. append()
    // projects out the coordinate seeds and drops dependent directions.
    void explore_complement(int roots, int limit)
    {
        const int first = size();
        std::mt19937 generator(42);
        random::UniformReal sample(-1., 1.);
        for (int r = 0; r < roots && size() < limit; ++r)
        {
            Vector x(vectors_.front().size());
            std::ranges::generate(x, [&] { return sample(generator); });
            append(std::move(x));
        }
        for (int j = first; j < size() && size() < limit; ++j)
            append(images_[j]);
    }
    /// @brief Keep neighbouring Ritz vectors and their images across restarts.
    /// Orthonormalize the nonorthogonal right eigenvectors in the smaller
    /// coefficient space. Linearity gives J(VQ) = (JV)Q without new images.
    void restart(const linalg::RealMatrix& coefficients, const std::vector<int>& order, int count)
    {
        const int m = size();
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
            auto [vector, image] = combine(x);
            columns.push_back(std::move(x));
            retained.push_back(std::move(vector));
            products.push_back(std::move(image));
        }
        vectors_ = std::move(retained);
        images_ = std::move(products);
        cached_ = 0;
    }
    [[nodiscard]] int size() const { return static_cast<int>(vectors_.size()); }
    /// @brief The vector with the given coefficients, and its image.
    [[nodiscard]] std::pair<Vector, Vector> combine(const auto& coefficients) const
    {
        Vector x(vectors_.front().size());
        Vector image(x.size());
        for (int j = 0; j < size(); ++j)
        {
            for (std::size_t i = 0; i < x.size(); ++i)
            {
                x[i] += coefficients[j] * vectors_[j][i];
                image[i] += coefficients[j] * images_[j][i];
            }
        }
        return {std::move(x), std::move(image)};
    }
    /// @brief Retain the first count orthonormal Ritz columns of a symmetric solve.
    /// For orthonormal Q, VQ remains orthonormal and A(VQ) = (AV)Q.
    /// Rotating the cached images saves one operator application per retained column.
    void restart_orthonormal(const linalg::RealMatrix& coefficients, int count)
    {
        std::vector<Vector> vectors;
        std::vector<Vector> images;
        for (int k = 0; k < count; ++k)
        {
            auto [x, image] = combine(xt::view(coefficients, xt::all(), k));
            vectors.push_back(std::move(x));
            images.push_back(std::move(image));
        }
        vectors_ = std::move(vectors);
        images_ = std::move(images);
        cached_ = 0;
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

// An invariant satellite subspace can be invisible from one-hole guesses alone.
inline std::vector<int> charged_seeds(const std::vector<double>& diagonal, int roots, int limit, int singles)
{
    const int n = static_cast<int>(diagonal.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    if (n <= limit)
        return order;
    if (singles == 0)
    {
        order.resize(std::min<long long>(limit / 2, 2LL * roots + 8));
        return order;
    }
    int holes = 0;
    int satellites = 0;
    std::vector<int> seeds;
    for (int index : order)
    {
        int& count = index < singles ? holes : satellites;
        if (count++ < roots + 2)
            seeds.push_back(index);
    }
    return seeds;
}

template <bool Hermitian>
std::vector<int> charged_ritz(const linalg::RealMatrix& matrix, linalg::RealVector& wr, linalg::RealVector& wi,
                              linalg::RealMatrix& right)
{
    std::vector<int> order(matrix.shape(0));
    std::iota(order.begin(), order.end(), 0);
    if constexpr (Hermitian)
    {
        std::tie(wr, right) = xt::linalg::eigh(matrix);
    }
    else
    {
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "EOM");
        std::ranges::stable_sort(order, [&](int i, int j) { return wr(i) < wr(j); });
    }
    return order;
}

// Block Davidson with cached images. Both borders are independent for J != J^T.
template <class Result, bool Hermitian = false, class Action>
Result charged_davidson(const std::vector<double>& diagonal, int roots, Action apply, int singles = 0)
{
    using Vector = std::vector<double>;
    const int n = static_cast<int>(diagonal.size());
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid EOM root count");
    const int limit = static_cast<int>(std::min<long long>(n, std::max(Hermitian ? 48LL : 80LL, 8LL * roots)));
    DavidsonBasis<Action> basis(apply);
    constexpr auto dot = DavidsonBasis<Action>::dot;
    const auto seeds = charged_seeds(diagonal, roots, limit, singles);
    for (int index : seeds)
    {
        Vector x(n);
        x[index] = 1;
        basis.append(std::move(x));
    }
    linalg::RealMatrix projected = xt::zeros<double>({limit, limit});
    for (int step = 0; step < 150; ++step)
    {
        const int m = basis.size();
        if (m < roots)
            break;
        const linalg::RealMatrix matrix = basis.project(projected);
        linalg::RealMatrix right;
        linalg::RealVector wr;
        linalg::RealVector wi;
        const auto order = charged_ritz<Hermitian>(matrix, wr, wi, right);
        // A real doublet can appear as a conjugate pair in a truncated basis.
        // Keep both columns even when the requested range ends on the first.
        const auto complete_pairs = [&](int count) {
            return !Hermitian && wi(order[count - 1]) > 0 ? count + 1 : count;
        };
        const int targets = complete_pairs(roots);
        Result result;
        std::vector<Vector> corrections;
        for (int r = 0; r < targets; ++r)
        {
            const int k = order[r];
            auto [x, res] = basis.combine(xt::view(right, xt::all(), k));
            // For z = x + i y, expand with both (J - Re w)x and (J - Re w)y.
            // Each column must independently pass the normalized real residual.
            subtract_scaled(res, wr(k), x);
            double norm = std::sqrt(dot(res, res));
            if (norm <= 1e-9 && (!Hermitian || corrections.empty()))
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
            if (r < roots)
            {
                result.energy_ev.push_back(wr(k) * units::kHartreeInEv);
                result.residual_norm_ha.push_back(norm);
            }
            if (norm > 1e-9)
            {
                precondition(res, wr(k), diagonal);
                corrections.push_back(std::move(res));
            }
        }
        if (corrections.empty())
        {
            if constexpr (!Hermitian)
            {
                result.converged = true;
            }
            else if (step == 0 && m < n)
            {
                // An exact seed can miss a lower, disconnected satellite block.
                basis.explore_complement(roots, limit);
                continue;
            }
            return result;
        }
        if (m == n)
            break;
        if (m + corrections.size() > static_cast<size_t>(limit))
        {
            if constexpr (Hermitian)
            {
                basis.restart_orthonormal(right, roots);
            }
            else
            {
                // Retain neighbouring Ritz pairs together across a dense excitation band.
                basis.restart(right, order, complete_pairs(static_cast<int>(seeds.size())));
            }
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
