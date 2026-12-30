#pragma once
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <random>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
namespace adc3_detail
{
using Vector = std::vector<double>;
template <class Action, class Operator>
void seed(DavidsonBasis<Action>& basis, Operator& matrix, int n_states, int guesses)
{
    const auto& diagonal = matrix.diagonal();
    const int n = static_cast<int>(diagonal.size());
    // Ritz vectors of the full singles block resolve close groups much
    // earlier than orbital-gap guesses. Also seed low independent doubles.
    const auto modes = xt::linalg::eigh(matrix.singles_matrix());
    const auto& vectors = std::get<1>(modes);
    const int ns = matrix.singles();
    for (int j = 0; j < std::min(ns, guesses); ++j)
    {
        Vector x(n);
        for (int i = 0; i < ns; ++i)
        {
            x[i] = vectors(i, j);
        }
        basis.append(std::move(x));
    }
    std::vector<int> order(n - ns);
    std::iota(order.begin(), order.end(), ns);
    const int doubles = std::min(n - ns, n_states);
    std::partial_sort(order.begin(), order.begin() + doubles, order.end(),
                      [&](int i, int j) { return diagonal[i] < diagonal[j]; });
    for (int j = 0; j < doubles; ++j)
    {
        Vector x(n);
        x[order[j]] = 1.;
        basis.append(std::move(x));
    }
    // Low diagonal entries can all miss a symmetry sector. Mix independent
    // directions across both spins and doubles, including that sector even
    // when its first diagonal entry is high.
    std::mt19937 generator(42);
    std::uniform_real_distribution<double> sample(-1., 1.);
    for (int j = 0; j < n_states && basis.size() < n; ++j)
    {
        Vector x(n);
        std::ranges::generate(x, [&] { return sample(generator); });
        basis.append(std::move(x));
    }
}
} // namespace adc3_detail

template <class Result, class Operator>
Result adc3_davidson(Operator& matrix, int n_states)
{
    using adc3_detail::Vector;
    const auto& diagonal = matrix.diagonal();
    const int n = static_cast<int>(diagonal.size());
    if (n_states > n)
    {
        throw std::invalid_argument("ADC(3) root count exceeds the excitation dimension");
    }
    if (!std::ranges::all_of(diagonal, [](double v) { return std::isfinite(v); }))
    {
        throw std::runtime_error("Nonfinite ADC(3) diagonal");
    }
    auto action = [&](const Vector& x) { return matrix.apply(x); };
    DavidsonBasis basis(action);
    const int limit = static_cast<int>(std::min<long long>(n, std::max(64LL, 12LL * n_states)));
    const int guesses = static_cast<int>(std::min<long long>(n, 2LL * n_states + 2));
    adc3_detail::seed(basis, matrix, n_states, guesses);
    linalg::RealMatrix cache = xt::zeros<double>({limit, limit});
    constexpr double tolerance = 1e-9;
    for (int iteration = 0; iteration < 160; ++iteration)
    {
        const int m = basis.size();
        const auto [w, u] = xt::linalg::eigh(basis.project(cache));
        std::vector<Vector> corrections;
        std::vector<Vector> roots;
        for (int j = 0; j < n_states; ++j)
        {
            auto [x, r] = basis.combine(u, j);
            subtract_scaled(r, w(j), x);
            const double norm = std::sqrt(decltype(basis)::dot(r, r));
            if (!std::isfinite(norm))
            {
                throw std::runtime_error("Nonfinite ADC(3) residual");
            }
            if (norm > tolerance)
            {
                precondition(r, w(j), diagonal);
                corrections.push_back(std::move(r));
            }
            roots.push_back(std::move(x));
        }
        if (corrections.empty())
        {
            Result result;
            for (int j = 0; j < n_states; ++j)
            {
                auto& x = roots[j];
                const double length = std::sqrt(decltype(basis)::dot(x, x));
                for (auto& v : x)
                {
                    v /= length;
                }
                auto r = action(x);
                subtract_scaled(r, w(j), x);
                const double norm = std::sqrt(decltype(basis)::dot(r, r));
                if (!(norm <= tolerance))
                {
                    throw std::runtime_error("ADC(3) full residual exceeds tolerance");
                }
                result.energy_ev.push_back(w(j) * units::kHartreeInEv);
                result.residual_norm_ha.push_back(norm);
            }
            if constexpr (requires { matrix.strengths(roots); })
                result.spec_factor = matrix.strengths(roots);
            return result;
        }
        if (m == n)
        {
            break;
        }
        if (m + corrections.size() > static_cast<std::size_t>(limit))
        {
            auto keep = std::move(roots);
            for (int j = n_states; j < std::min(m, guesses); ++j)
            {
                keep.push_back(basis.combine(u, j).first);
            }
            basis.clear();
            for (auto& x : keep)
            {
                basis.append(std::move(x));
            }
        }
        const int start = basis.size();
        for (auto& r : corrections)
        {
            basis.append(std::move(r));
        }
        if (basis.size() == start)
        {
            break;
        }
    }
    throw std::runtime_error("ADC(3) Davidson residual did not converge");
}
} // namespace ATV::cpu::scf::internal
