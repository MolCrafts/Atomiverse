/// @file
/// @brief M06-2X enhancement factors of Zhao and Truhlar, Theor. Chem.
/// Acc. 120, 215 (2008), doi:10.1007/s00214-007-0310-x.
#pragma once

#include "atomiverse/core/unit_constants.h"
#include <array>
#include <cmath>
#include <cstddef>

namespace ATV::cpu::xc::internal::m062x
{
inline const double uniform = 0.3 * std::pow(6 * units::pi * units::pi, 2.0 / 3);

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

// x is the squared reduced gradient and y = 2 tau / n^(5/3). Both
// add over spins in the opposite-spin factor. dz/dy is one.
template <bool First, const Fit& fit>
inline Factor correlation(double x, double y)
{
    constexpr bool same_spin = &fit == &like;
    const double z = y - (same_spin ? 2 : 4) * uniform;
    const double q = 1 / (1 + fit.gamma * x);
    auto p = polynomial<First>(fit.c, fit.gamma * x * q);
    double dp_dz = 0;
    if constexpr (same_spin)
    {
        // Only the same-spin polynomial is damped by 1 - exp(-(y/1e-10)^2).
        // Use y directly, since undoing the uniform shift loses small tau.
        // Beyond 28 widths the exponential underflows in double precision.
        constexpr double width = 1e-10;
        if (y < 28 * width)
        {
            const double u = y / width;
            const double weight = -std::expm1(-u * u);
            if constexpr (First)
            {
                dp_dz = p.value * (2 * u / width) * std::exp(-u * u);
                p.slope *= weight;
            }
            p.value *= weight;
        }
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
