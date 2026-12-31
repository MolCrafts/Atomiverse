/// @file cpu/finite_element/internal/hex8_mass.h
/// @brief Row sums of the trilinear brick mass matrix at unit density.
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace ATV::cpu::fem::internal
{

// Integrate N_a det J directly: summing the consistent matrix over its
// second index replaces sum_b N_b by one, before any nodes are held.
// The integrand has degree at most three in each reference coordinate.
inline std::optional<std::array<double, 8>> hex8_nodal_volumes(const std::array<std::array<double, 3>, 8>& position)
{
    constexpr std::array<std::array<int, 3>, 8> corner{{
        {0, 0, 0},
        {1, 0, 0},
        {1, 1, 0},
        {0, 1, 0},
        {0, 0, 1},
        {1, 0, 1},
        {1, 1, 1},
        {0, 1, 1},
    }};
    // Form the Jacobian in local coordinates, even far from the origin.
    auto offset = position;
    for (auto& point : offset)
    {
        for (int d = 0; d < 3; ++d)
            point[d] -= position[0][d];
    }

    std::array<double, 8> volume{};
    const auto sample = [&](double u, double v, double w, double weight) {
        const std::array x{1 - u, u};
        const std::array y{1 - v, v};
        const std::array z{1 - w, w};
        std::array<std::array<double, 3>, 3> jacobian{};
        for (int a = 1; a < 8; ++a)
        {
            const auto [i, j, k] = corner[a];
            const double dx = (2 * i - 1) * y[j] * z[k];
            const double dy = (2 * j - 1) * x[i] * z[k];
            const double dz = (2 * k - 1) * x[i] * y[j];
            for (int d = 0; d < 3; ++d)
            {
                jacobian[0][d] += offset[a][d] * dx;
                jacobian[1][d] += offset[a][d] * dy;
                jacobian[2][d] += offset[a][d] * dz;
            }
        }
        const auto& [p, q, r] = jacobian;
        const double det = p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) +
                           p[2] * (q[0] * r[1] - q[1] * r[0]);
        if (weight == 0)
        {
            // A wedge or a pyramid is a brick with repeated corners, where the determinant vanishes.
            // Only a reversed corner is wrong.
            double lengths = 1;
            for (const auto& row : jacobian)
                lengths *= std::hypot(row[0], row[1], row[2]);
            return det >= -64 * std::numeric_limits<double>::epsilon() * lengths;
        }
        if (!(det > 0) || !std::isfinite(det))
            return false;
        for (int a = 0; a < 8; ++a)
        {
            const auto [i, j, k] = corner[a];
            volume[a] += weight * det * x[i] * y[j] * z[k];
        }
        return true;
    };

    // Gauss points alone can miss an inverted corner. These extra
    // samples check orientation only and contribute no mass.
    for (const auto& [i, j, k] : corner)
    {
        if (!sample(i, j, k, 0))
            return std::nullopt;
    }

    // Check the stiffness points as well as the three-point rule used
    // for consistent mass. They sample different parts of a warped cell.
    constexpr double kOffset = 0.28867513459481287; // 1 / (2 sqrt(3))
    constexpr std::array points{0.5 - kOffset, 0.5 + kOffset};
    for (double w : points)
    {
        for (double v : points)
        {
            for (double u : points)
            {
                if (!sample(u, v, w, 0.125))
                    return std::nullopt;
            }
        }
    }

    constexpr double kOuter = 0.3872983346207417; // sqrt(3 / 5) / 2
    constexpr std::array probe{0.5 - kOuter, 0.5, 0.5 + kOuter};
    for (double w : probe)
    {
        for (double v : probe)
        {
            for (double u : probe)
            {
                if (!sample(u, v, w, 0))
                    return std::nullopt;
            }
        }
    }
    for (double part : volume)
    {
        if (!(part > 0) || !std::isfinite(part))
            return std::nullopt;
    }
    return volume;
}

} // namespace ATV::cpu::fem::internal
