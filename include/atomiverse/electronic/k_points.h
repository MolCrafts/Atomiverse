/// @file electronic/k_points.h
/// @brief Values that name the k points of a periodic calculation, for every
///        method and backend.
#pragma once

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ATV::electronic
{

/// @brief A regular Monkhorst–Pack mesh.
struct MonkhorstPack
{
    /// @brief Points along each reciprocal axis.
    std::array<int, 3> mesh{1, 1, 1};
    /// @brief Center the ordinary mesh on Γ. Incompatible with explicit offsets.
    bool gamma_centered = false;
    /// @brief Keep one point of each pair (k, −k) with the weight of both.
    bool time_reversal = true;

    /// @brief Absolute half-step flags s for (i + s/2)/N, i = 0,...,N-1.
    ///        Without flags the first point is (1-N)/(2N) before centering.
    std::optional<std::array<int, 3>> offsets = std::nullopt;

    /// @brief Check the mesh before assignment or sampling.
    /// @return Number of points before folding, representable by the band solvers.
    /// @throws std::invalid_argument for invalid axes, offsets or conflicting centering.
    [[nodiscard]] int validate() const
    {
        if (offsets && gamma_centered)
            throw std::invalid_argument("MonkhorstPack: offsets and gamma_centered are mutually exclusive");
        int count = 1;
        for (int d = 0; d < 3; ++d)
        {
            if (mesh[d] < 1)
                throw std::invalid_argument("MonkhorstPack: the point count on each k mesh axis must be positive");
            if (count > std::numeric_limits<int>::max() / mesh[d])
                throw std::invalid_argument("MonkhorstPack: k mesh exceeds the point index range");
            count *= mesh[d];
            if (offsets && (*offsets)[d] != 0 && (*offsets)[d] != 1)
                throw std::invalid_argument("MonkhorstPack: offsets must be 0 or 1");
        }
        return count;
    }

    /// @brief Does this mesh sample only the origin?
    /// @return True for an unshifted singleton on every axis.
    [[nodiscard]] bool is_gamma_only() const
    {
        return mesh == std::array{1, 1, 1} && (!offsets || *offsets == std::array{0, 0, 0});
    }

    friend bool operator==(const MonkhorstPack&, const MonkhorstPack&) = default;
};

/// @brief An explicit list of k points.
struct KPointList
{
    /// @brief Fractional coordinates.
    std::vector<std::array<double, 3>> points;
    /// @brief Relative weights, one per point; normalized to unit sum.
    std::vector<double> weights;
};

} // namespace ATV::electronic
