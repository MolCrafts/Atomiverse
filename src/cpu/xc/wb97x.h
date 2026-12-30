/// @file cpu/xc/wb97x.h
/// @brief Chai and Head-Gordon, J. Chem. Phys. 128, 084106 (2008), Table I.
#pragma once

#include <array>

namespace ATV::cpu::xc::internal::wb97x
{
using Coefficients = std::array<double, 5>;
inline constexpr Coefficients exchange{0.842294, 0.726479, 1.04760, -5.70635, 13.2794};
inline constexpr Coefficients same_spin{1., -4.33879, 18.2308, -31.743, 17.2901};
inline constexpr Coefficients opposite_spin{1., 2.37031, -11.3995, 6.58405, -3.78132};

struct Enhancement
{
    double value, derivative;
};

// Differentiate the Horner recurrence in u, then pull back to q = |grad n|²/n^(8/3).
inline Enhancement enhance(const Coefficients& c, double gamma, double q)
{
    const double inverse = 1 / (1 + gamma * q);
    const double u = gamma * q * inverse;
    double p = c.back();
    double dp = 0;
    for (int i = 3; i >= 0; --i)
    {
        dp = p + u * dp;
        p = c[i] + u * p;
    }
    return {p, dp * gamma * inverse * inverse};
}
} // namespace ATV::cpu::xc::internal::wb97x
