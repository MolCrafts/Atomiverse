#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
namespace ATV::cpu::scf::internal
{
// Block Davidson with cached images. Both borders are independent for J != J^T.
template <class Result, class Action>
Result charged_davidson(const std::vector<double>& diagonal, int roots, Action apply)
{
    using Vector = std::vector<double>;
    const int n = diagonal.size();
    if (roots < 1 || roots > n)
        throw std::invalid_argument("Invalid charged EOM root count");
    const int limit = std::min<long long>(n, std::max(48LL, 8LL * roots));
    std::vector<Vector> basis;
    std::vector<Vector> images;
    auto dot = [](const Vector& x, const Vector& y) { return std::inner_product(x.begin(), x.end(), y.begin(), 0.); };
    auto append = [&](Vector x) {
        for (int pass = 0; pass < 2; ++pass)
        {
            for (const auto& col : basis)
            {
                double scale = dot(x, col);
                for (int i = 0; i < n; ++i)
                    x[i] -= scale * col[i];
            }
        }
        double norm = std::sqrt(dot(x, x));
        if (norm < 1e-12)
            return;
        for (auto& value : x)
            value /= norm;
        images.push_back(apply(x));
        basis.push_back(std::move(x));
    };
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    const int guesses = n <= limit ? n : std::min<long long>(limit / 2, 2LL * roots + 8);
    for (int k = 0; k < guesses; ++k)
    {
        Vector x(n);
        x[order[k]] = 1;
        append(std::move(x));
    }
    linalg::RealMatrix projected = xt::zeros<double>({limit, limit});
    int cached = 0;
    for (int step = 0; step < 150; ++step)
    {
        int m = basis.size();
        linalg::RealMatrix matrix = xt::zeros<double>({m, m});
        linalg::RealMatrix right;
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < m; ++j)
            {
                if (i >= cached || j >= cached)
                    projected(i, j) = dot(basis[i], images[j]);
                matrix(i, j) = projected(i, j);
            }
        }
        cached = m;
        linalg::RealVector wr;
        linalg::RealVector wi;
        linalg::eig_nonsymmetric(matrix, wr, wi, &right, "charged EOM");
        std::vector<int> real;
        for (int k = 0; k < m; ++k)
        {
            if (wi(k) == 0)
                real.push_back(k);
        }
        std::sort(real.begin(), real.end(), [&](int i, int j) { return wr(i) < wr(j); });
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
                for (int i = 0; i < n; ++i)
                {
                    x[i] += right(j, k) * basis[j][i];
                    res[i] += right(j, k) * images[j][i];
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
            cached = 0;
            basis.clear();
            images.clear();
            for (auto& x : keep)
                append(std::move(x));
        }
        auto before = basis.size();
        for (auto& x : corrections)
            append(std::move(x));
        if (basis.size() == before)
            break;
    }
    throw std::runtime_error("charged EOM right residual did not converge");
}
} // namespace ATV::cpu::scf::internal
