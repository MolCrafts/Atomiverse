/// @file core/internal/special_functions.h
/// @brief Quadrature nodes and special functions that some C++ standard libraries lack.
#pragma once

#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace ATV::detail
{

/// @brief Gauss–Legendre nodes and weights on [-1, 1].
struct GaussLegendre
{
    std::vector<double> x; ///< Nodes in ascending order.
    std::vector<double> w; ///< Weights, their sum is 2.

    /// @brief Find the roots of P_n by Newton iteration (nodes to about 1e-15).
    /// @param n Positive number of nodes.
    explicit GaussLegendre(int n) : x(n), w(n)
    {
        for (int i = 0; i < (n + 1) / 2; ++i)
        {
            double z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
            double slope = 0.0;
            for (int it = 0; it < 100; ++it)
            {
                double p0 = 1.0;
                double p1 = 0.0;
                for (int j = 0; j < n; ++j)
                {
                    const double p2 = p1;
                    p1 = p0;
                    p0 = ((2.0 * j + 1.0) * z * p1 - j * p2) / (j + 1.0);
                }
                slope = n * (z * p0 - p1) / (z * z - 1.0);
                const double dz = p0 / slope;
                z -= dz;
                if (std::abs(dz) < 1e-15)
                {
                    break;
                }
            }
            x[i] = -z;
            x[n - 1 - i] = z;
            w[i] = 2.0 / ((1.0 - z * z) * slope * slope);
            w[n - 1 - i] = w[i];
        }
    }
};

/// @brief Spherical Bessel function j_l(x).
///
/// Ascending series up to x = l + 1, upward recurrence from j_0 and j_1 above,
/// where it is stable.
/// @param l Order, ≥ 0.
/// @param x Argument, ≥ 0.
/// @return j_l(x).
inline double spherical_bessel(int l, double x)
{
    if (x <= l + 1)
    {
        double term = 1;
        for (int k = 1; k <= l; ++k)
        {
            term *= x / (2 * k + 1);
        }
        double sum = term;
        for (int k = 1; std::abs(term) > std::numeric_limits<double>::epsilon() * std::abs(sum); ++k)
        {
            term *= -x * x / (2.0 * k * (2 * (l + k) + 1));
            sum += term;
        }
        return sum;
    }
    double below = std::sin(x) / x;
    if (l == 0)
    {
        return below;
    }
    double value = (below - std::cos(x)) / x;
    for (int k = 1; k < l; ++k)
    {
        const double above = (2 * k + 1) / x * value - below;
        below = value;
        value = above;
    }
    return value;
}

/// @brief Exponential integral E_1(x) = ∫_x^∞ exp(-t)/t dt.
///
/// Convergent series up to x = 1, continued fraction above.
/// @param x Positive argument.
/// @return E_1(x), 0 where it underflows.
inline double exponential_integral_e1(double x)
{
    if (x <= 1)
    {
        double sum = -std::numbers::egamma - std::log(x);
        double power = 1;
        for (int k = 1; k <= 20; ++k)
        {
            power *= -x / k;
            sum -= power / k;
        }
        return sum;
    }
    // Lentz evaluation of exp(-x) / (x+1 - 1/(x+3 - 4/(x+5 - ...))).
    double b = x + 1;
    double c = std::numeric_limits<double>::max();
    double d = 1 / b;
    double h = d;
    for (int k = 1; k <= 200; ++k)
    {
        const double a = -static_cast<double>(k) * k;
        b += 2;
        d = 1 / (a * d + b);
        c = b + a / c;
        const double step = c * d;
        h *= step;
        if (std::abs(step - 1) <= std::numeric_limits<double>::epsilon())
        {
            break;
        }
    }
    return h * std::exp(-x);
}

} // namespace ATV::detail
