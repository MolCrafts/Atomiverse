/// @file src/cpu/semiempirical/dftb2_potential.h
/// @brief Molecular electrostatic potential at arbitrary observation points.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/unit_constants.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{
// Each observation samples the whole molecular charge distribution.
// These points are external to the Frame and have no atom neighbor rows.
template <class Axis>
inline std::vector<double> electrostatic_potential(const std::array<Axis, 3>& coordinates,
                                                   std::span<const double> charges,
                                                   std::span<const std::array<double, 3>> positions)
{
    if (positions.empty())
        throw std::invalid_argument("DFTB2: supply at least one Cartesian point [Å]");
    constexpr double softening = 1e-6 * units::kBohrInAngstrom;
    std::vector<double> values;
    values.reserve(positions.size());
    for (const auto& point : positions)
    {
        double sum = 0.;
        for (std::size_t i = 0; i < charges.size(); ++i)
        {
            const double dx = point[0] - coordinates[0][i];
            const double dy = point[1] - coordinates[1][i];
            const double dz = point[2] - coordinates[2][i];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 == 0. || !std::isfinite(r2))
                throw std::invalid_argument("DFTB2: supply finite points away from nuclei [Å]");
            // A positive net Mulliken charge lowers the energy of a probe electron.
            sum -= charges[i] / std::sqrt(r2 + softening * softening);
        }
        values.push_back(sum * units::kBohrInAngstrom);
    }
    return values;
}
} // namespace ATV::cpu::semiempirical::internal::dftb2
