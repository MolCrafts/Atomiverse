#pragma once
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
    // Probe the complement with a reproducible block Krylov space. append()
    // projects out the coordinate seeds and drops dependent directions.
    void explore_complement(int roots, int limit)
    {
        const int first = size();
        std::minstd_rand generator;
        std::uniform_real_distribution<double> sample(-1., 1.);
        for (int r = 0; r < roots && size() < limit; ++r)
        {
            Vector x(vectors_.front().size());
            std::ranges::generate(x, [&] { return sample(generator); });
            append(std::move(x));
        }
        for (int j = first; j < size() && size() < limit; ++j)
            append(images_[j]);
    }
    void clear()
    {
        vectors_.clear();
        images_.clear();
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
    /// @brief Retain the first count orthonormal Ritz columns of a symmetric solve.
    /// For orthonormal Q, VQ remains orthonormal and A(VQ) = (AV)Q.
    /// Rotating the cached images saves one operator application per retained column.
    void restart_orthonormal(const linalg::RealMatrix& coefficients, int count)
    {
        std::vector<Vector> vectors;
        std::vector<Vector> images;
        for (int k = 0; k < count; ++k)
        {
            auto [x, image] = combine(coefficients, k);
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
std::vector<int> charged_ritz(const linalg::RealMatrix& matrix, int roots, linalg::RealVector& wr,
                              linalg::RealMatrix& right)
{
    const int m = static_cast<int>(matrix.shape(0));
    std::vector<int> real;
    if constexpr (Hermitian)
    {
        std::tie(wr, right) = xt::linalg::eigh(matrix);
        real.resize(m);
        std::iota(real.begin(), real.end(), 0);
    }
    else
    {
        linalg::RealVector wi;
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "charged EOM");
        for (int k = 0; k < m; ++k)
        {
            if (wi(k) == 0)
                real.push_back(k);
        }
        std::ranges::sort(real, [&](int i, int j) { return wr(i) < wr(j); });
        if (static_cast<int>(real.size()) < roots)
            throw std::runtime_error("Insufficient real charged EOM roots");
    }
    return real;
}

// Block Davidson with cached images. Both borders are independent for J != J^T.
template <class Result, bool Hermitian = false, class Action>
Result charged_davidson(const std::vector<double>& diagonal, int roots, Action apply, int singles = 0)
{
    using Vector = std::vector<double>;
    const int n = static_cast<int>(diagonal.size());
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid charged EOM root count");
    const int limit = static_cast<int>(std::min<long long>(n, std::max(48LL, 8LL * roots)));
    DavidsonBasis<Action> basis(apply);
    constexpr auto dot = DavidsonBasis<Action>::dot;
    for (int index : charged_seeds(diagonal, roots, limit, singles))
    {
        Vector x(n);
        x[index] = 1;
        basis.append(std::move(x));
    }
    linalg::RealMatrix projected = xt::zeros<double>({limit, limit});
    for (int step = 0; step < 150; ++step)
    {
        const int m = basis.size();
        const linalg::RealMatrix matrix = basis.project(projected);
        linalg::RealMatrix right;
        linalg::RealVector wr;
        const auto real = charged_ritz<Hermitian>(matrix, roots, wr, right);
        Result result;
        std::vector<Vector> keep;
        std::vector<Vector> corrections;
        for (int r = 0; r < roots; ++r)
        {
            const int k = real[r];
            auto [x, res] = basis.combine(right, k);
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
                throw std::runtime_error("Nonfinite charged EOM residual");
            result.energy_ev.push_back(wr(k) * units::kHartreeInEv);
            result.residual_norm_ha.push_back(norm);
            keep.push_back(std::move(x));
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
