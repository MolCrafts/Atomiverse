/// @file electronic/k_points.h
/// @brief Values that name the k points of a periodic calculation, for every
///        method and backend.
#pragma once

#include <array>
#include <vector>

namespace ATV::electronic
{

/// @brief A regular Monkhorst–Pack mesh.
struct MonkhorstPack
{
    /// @brief Points along each reciprocal axis; {1, 1, 1} is Γ alone.
    std::array<int, 3> mesh{1, 1, 1};
    /// @brief Shift the mesh so that it contains Γ. An odd mesh always does.
    bool gamma_centered = false;
    /// @brief Keep one point of each pair (k, −k) with the weight of both.
    bool time_reversal = true;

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
