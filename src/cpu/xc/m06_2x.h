/// @file
/// @brief M06-2X enhancement factors of Zhao and Truhlar, Theor. Chem.
/// Acc. 120, 215 (2008), doi:10.1007/s00214-007-0310-x.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

namespace ATV::cpu::xc::internal::m062x
{
// The exchange coefficients already include the semilocal weight.
inline constexpr std::array exchange{0.46,     -0.2206052, -0.09431788, 2.164494,  -2.556466, -14.22133,
                                     15.55044, 35.98078,   -27.22754,   -39.24093, 15.22808,  15.22227};

struct Fit
{
    double gamma, alpha;
    std::array<double, 5> c, d;
};

inline constexpr Fit like{0.06,
                          0.00515088,
                          {0.3097855, -5.528642, 13.4742, -32.13623, 28.46742},
                          {0.6902145, 0.09847204, 0.2214797, -0.001968264, -0.006775479}};
inline constexpr Fit unlike{0.0031,
                            0.00304966,
                            {0.8833596, 33.57972, -70.43548, 49.78271, -18.52891},
                            {0.1166404, -0.09120847, -0.06726189, 0.0000672058, 0.0008448011}};

struct Polynomial
{
    double value, slope;
};

template <bool First, std::size_t N>
inline Polynomial polynomial(const std::array<double, N>& c, double x)
{
    Polynomial p{c.back(), 0};
    for (std::size_t i = N - 1; i > 0; --i)
    {
        if constexpr (First)
            p.slope = p.slope * x + p.value;
        p.value = p.value * x + c[i - 1];
    }
    return p;
}

struct Factor
{
    double value, dx, dz;
};

// x denotes the squared reduced gradient. Both variables are additive
// over spins in the opposite-spin factor. The z² coefficient vanishes.
template <bool First>
inline Factor correlation(const Fit& fit, double x, double z, std::optional<double> same_spin_tau = std::nullopt)
{
    const double q = 1 / (1 + fit.gamma * x);
    auto p = polynomial<First>(fit.c, fit.gamma * x * q);
    // Only the same-spin polynomial carries 1 - exp(-(y/width)^2).
    // Use y = 2 tau / n^(5/3) directly, since undoing the uniform shift
    // in z loses small tau. The exponential underflows beyond 28 widths.
    constexpr double width = 1e-10;
    double dp_dz = 0;
    if (same_spin_tau && *same_spin_tau < 28 * width)
    {
        const double u = *same_spin_tau / width;
        const double weight = -std::expm1(-u * u);
        if constexpr (First)
        {
            dp_dz = p.value * (2 * u / width) * std::exp(-u * u);
            p.slope *= weight;
        }
        p.value *= weight;
    }
    const auto& d = fit.d;
    const double r = 1 / (1 + fit.alpha * (x + z));
    const double linear = d[1] * x + d[2] * z;
    const double quadratic = x * (d[3] * x + d[4] * z);
    Factor f{p.value + r * (d[0] + r * (linear + r * quadratic)), 0, 0};
    if constexpr (First)
    {
        const double common = -fit.alpha * (d[0] + r * (2 * linear + 3 * r * quadratic));
        f.dx = p.slope * fit.gamma * q * q + r * r * (common + d[1] + r * (2 * d[3] * x + d[4] * z));
        f.dz = dp_dz + r * r * (common + d[2] + r * d[4] * x);
    }
    return f;
}
} // namespace ATV::cpu::xc::internal::m062x
