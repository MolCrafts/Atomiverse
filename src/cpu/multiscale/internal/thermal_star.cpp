/// @file cpu/multiscale/internal/thermal_star.cpp
/// @brief Uniformization and scaling and squaring for positive heat exchange.
#include "atomiverse/cpu/multiscale/internal/thermal_star.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{
using Matrix = std::vector<long double>;

void multiply(const Matrix& a, const Matrix& b, Matrix& out, std::size_t n)
{
    std::ranges::fill(out, 0);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t k = 0; k < n; ++k)
        {
            for (std::size_t j = 0; j < n; ++j)
                out[i * n + j] += a[i * n + k] * b[k * n + j];
        }
    }
}

// Remove the common Poisson factor and keep constant temperatures invariant while squaring.
void normalize(Matrix& p, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        long double sum = 0;
        for (std::size_t j = 0; j < n; ++j)
            sum += p[i * n + j];
        for (std::size_t j = 0; j < n; ++j)
            p[i * n + j] /= sum;
    }
}

// For the integrated generator A, U = I + A/bound is stochastic. Every term is
// nonnegative, so even very weak edges survive many doublings of the interval.
Matrix transition(const Matrix& u, std::size_t n, long double bound)
{
    const int steps = std::max(0, static_cast<int>(std::ceil(std::log2(bound))) + 3);
    if (steps > 256)
        throw std::invalid_argument("unresolved thermal rate range");
    const long double mu = std::ldexp(bound, -steps);
    Matrix p(n * n);
    Matrix scratch(n * n);
    for (std::size_t i = 0; i < n; ++i)
        p[i * n + i] = 1;
    Matrix term = p;
    // mu <= 1/8. The omitted Poisson tail is bounded by 2 mu^19 / 19!.
    for (int order = 1; order <= 18; ++order)
    {
        multiply(term, u, scratch, n);
        for (std::size_t i = 0; i < p.size(); ++i)
        {
            term[i] = scratch[i] * (mu / order);
            p[i] += term[i];
        }
    }
    normalize(p, n);
    for (int i = 0; i < steps; ++i)
    {
        multiply(p, p, scratch, n);
        normalize(scratch, n);
        p.swap(scratch);
    }
    return p;
}
} // namespace

std::vector<double> thermal_star(std::span<const double> capacities, std::span<const double> temperatures,
                                 std::span<const double> weights, double conductance)
{
    if (capacities.size() != temperatures.size() || capacities.empty() || weights.size() != capacities.size() - 1 ||
        !std::isfinite(conductance) || conductance < 0)
        throw std::invalid_argument("expected a thermal center, matching leaves and nonnegative conductance");

    std::vector<std::size_t> active{0};
    long double sum = 0;
    for (std::size_t i = 0; i < capacities.size(); ++i)
    {
        if (!std::isfinite(capacities[i]) || capacities[i] <= 0 || !std::isfinite(temperatures[i]) ||
            temperatures[i] <= 0)
            throw std::invalid_argument("expected positive finite heat capacities and absolute temperatures");
        if (i == 0)
            continue;
        const double w = weights[i - 1];
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument("expected nonnegative finite contact weights");
        sum += w;
        if (w > 0)
            active.push_back(i);
    }
    if (std::abs(sum - 1) >= 1e-12L)
        throw std::invalid_argument("contact weights must sum to one");

    std::vector<double> result(temperatures.begin(), temperatures.end());
    if (conductance == 0)
        return result;
    long double total = 0;
    long double energy = 0;
    double least = capacities[0];
    double low = temperatures[0];
    double high = low;
    for (const auto i : active)
    {
        total += capacities[i];
        energy += static_cast<long double>(capacities[i]) * temperatures[i];
        least = std::min(least, capacities[i]);
        low = std::min(low, temperatures[i]);
        high = std::max(high, temperatures[i]);
    }
    if (low == high)
        return result;

    const auto n = active.size();
    std::vector<long double> a(n);
    std::vector<long double> b(n);
    long double center = 0;
    long double slow = std::numeric_limits<long double>::max();
    long double fast = 0;
    for (std::size_t j = 1; j < n; ++j)
    {
        const auto i = active[j];
        const long double edge = static_cast<long double>(conductance) * weights[i - 1];
        a[j] = edge / capacities[0];
        b[j] = edge / capacities[i];
        if (!(a[j] > 0 && b[j] > 0))
            throw std::invalid_argument("unresolved thermal rate range");
        center += a[j];
        slow = std::min(slow, b[j]);
        fast = std::max(fast, b[j]);
    }

    // The nonzero decay rates are the eigenvalues of diag(b) plus a positive
    // rank-one update. Bound the worst nodal error in the capacity norm before
    // replacing the connected component by its equilibrium temperature.
    const long double spread = std::log(static_cast<long double>(high) - low) + 0.5L * std::log(total / least);
    if (slow > std::max(40.0L, spread + 32))
    {
        const auto mean = static_cast<double>(energy / total);
        if (!std::isfinite(mean) || mean <= 0)
            throw std::invalid_argument("unresolved equilibrium temperature");
        for (auto i : active)
            result[i] = mean;
        return result;
    }

    const long double bound = center + fast;
    if (!std::isfinite(bound) || n > Matrix{}.max_size() / n)
        throw std::invalid_argument("unresolved thermal rate range or contact size");
    Matrix u(n * n);
    u[0] = fast / bound;
    for (std::size_t j = 1; j < n; ++j)
    {
        u[j] = a[j] / bound;
        u[j * n] = b[j] / bound;
        u[j * n + j] = 1 - u[j * n];
    }
    const auto p = transition(u, n, bound);
    for (std::size_t i = 0; i < n; ++i)
    {
        long double value = 0;
        for (std::size_t j = 0; j < n; ++j)
            value += p[i * n + j] * temperatures[active[j]];
        result[active[i]] = static_cast<double>(value);
        if (!std::isfinite(result[active[i]]) || result[active[i]] <= 0)
            throw std::invalid_argument("unresolved contact temperature");
    }
    return result;
}

} // namespace ATV::cpu::multiscale::internal
