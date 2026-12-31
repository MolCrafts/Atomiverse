/// @file cpu/multiscale/internal/oriented_brick.h
/// @brief Sufficient orientation test for a trilinear cell relative to its first corner.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

// Each column of the Jacobian is a bilinear interpolant of four directed edges.
// Group their triple products by the exponents of u, v and w. These are the
// triquadratic Bernstein coefficients of det J up to positive binomial factors.
// Requiring every coefficient to be positive is sufficient, not necessary.
inline bool oriented_brick(std::array<Vec3, 8> p)
{
    // Scale physical axes independently to bound the products and the roundoff guard.
    for (int d = 0; d < 3; ++d)
    {
        double scale = 0;
        for (const auto& point : p)
            scale = std::max(scale, std::abs(point[d]));
        if (!std::isnormal(scale))
            return false;
        for (auto& point : p)
            point[d] /= scale;
    }
    const std::array du{p[1] - p[0], p[2] - p[3], p[5] - p[4], p[6] - p[7]}; // v + 2w
    const std::array dv{p[3] - p[0], p[2] - p[1], p[7] - p[4], p[6] - p[5]}; // u + 2w
    const std::array dw{p[4] - p[0], p[5] - p[1], p[7] - p[3], p[6] - p[2]}; // u + 2v
    std::array<double, 27> coefficients{};
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < 4; ++k)
            {
                const int u = j % 2 + k % 2;
                const int v = i % 2 + k / 2;
                const int w = i / 2 + j / 2;
                coefficients[u + 3 * v + 9 * w] += du[i].dot(dv[j].cross(dw[k]));
            }
        }
    }
    return std::ranges::all_of(coefficients,
                               [](double value) { return value > 4096 * std::numeric_limits<double>::epsilon(); });
}

} // namespace ATV::cpu::multiscale::internal
