/// @file cpu/record/cube_grid.h
/// @brief Checks shared by molecular grid sampling and cube output.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/record/cube.h"

namespace ATV::cpu::recorder::internal
{

inline std::size_t sample_count(const std::array<int, 3>& dims)
{
    std::size_t points = 1;
    for (int dim : dims)
    {
        if (dim <= 0)
            throw std::invalid_argument("molecular grid: supply positive dimensions");
        if (points > std::vector<double>{}.max_size() / static_cast<std::size_t>(dim))
            throw std::invalid_argument("molecular grid: too many samples for a vector of doubles");
        points *= static_cast<std::size_t>(dim);
    }
    return points;
}

inline std::size_t checked_points(const CubeGrid& grid)
{
    const auto points = static_cast<std::size_t>(grid.n_points());
    for (int d = 0; d < 3; ++d)
    {
        if (!std::isfinite(grid.spacing[d]) || grid.spacing[d] <= 0)
            throw std::invalid_argument("cube grid: supply finite positive spacing");
        if (!std::isfinite(grid.origin[d]) || !std::isfinite(grid.origin[d] + (grid.dims[d] - 1) * grid.spacing[d]))
            throw std::invalid_argument("cube grid: supply finite sample coordinates in Bohr");
    }
    return points;
}

inline void validate_centers(const std::vector<scf::native::Shell>& shells)
{
    for (const auto& shell : shells)
    {
        for (double coordinate : shell.center)
        {
            if (!std::isfinite(coordinate))
                throw std::invalid_argument("cube grid: supply finite shell centers in Bohr");
        }
    }
}

} // namespace ATV::cpu::recorder::internal
