/// @file mesh.h
/// @brief A tetrahedral mesh as two Frame blocks, `nodes` and `elements`.
#pragma once

#include <array>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace fem_example {

using Real = ATV::StorageReal;
using Vec = std::array<double, 3>;

constexpr ATV::ColKey<Real> node_column(const char* key) {
    return {"nodes", key, ATV::kDynamicFieldId, ATV::ColDType::Storage};
}
constexpr ATV::ColKey<int> node_flag(const char* key) {
    return {"nodes", key, ATV::kDynamicFieldId, ATV::ColDType::Int};
}

inline constexpr std::array kPosition{node_column("x"), node_column("y"),
                                      node_column("z")}; ///< [m]
/// Four node rows per element, positively oriented.
inline constexpr ATV::ColKey<int> kElementNodes{
    "elements", "nodes", ATV::kDynamicFieldId, ATV::ColDType::Int};

/// Shape-function gradients [1/m] and volume [m³] of a linear tetrahedron.
struct Tetrahedron {
    std::array<int, 4> node;
    std::array<Vec, 4> gradient;
    double volume;

    /// @throws std::invalid_argument if `element` is flat or inverted.
    Tetrahedron(const ATV::cpu::Frame& frame, int element) {
        const auto nodes = frame.span(kElementNodes);
        const int count = frame.block("nodes").rows();
        for (int a = 0; a < 4; ++a) {
            node[a] = nodes(element, a);
            if (node[a] < 0 || node[a] >= count)
                throw std::invalid_argument(
                    "element " + std::to_string(element) + " names node "
                    + std::to_string(node[a]) + ", but the mesh has "
                    + std::to_string(count) + " nodes");
        }
        std::array<Vec, 3> edge;
        for (int d = 0; d < 3; ++d) {
            const auto x = frame.span(kPosition[d]);
            for (int a = 0; a < 3; ++a)
                edge[a][d] = x[node[a + 1]] - x[node[0]];
        }
        const auto cross = [](const Vec& a, const Vec& b) {
            return Vec{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                       a[0] * b[1] - a[1] * b[0]};
        };
        gradient[1] = cross(edge[1], edge[2]);
        gradient[2] = cross(edge[2], edge[0]);
        gradient[3] = cross(edge[0], edge[1]);
        const double det = edge[0][0] * gradient[1][0]
                           + edge[0][1] * gradient[1][1]
                           + edge[0][2] * gradient[1][2];
        volume = det / 6;
        if (!(volume > 0))
            throw std::invalid_argument(
                "element " + std::to_string(element) + " has volume "
                + std::to_string(volume)
                + "; order its nodes so that the volume is positive");
        for (int d = 0; d < 3; ++d) {
            for (int a = 1; a < 4; ++a)
                gradient[a][d] /= det;
            gradient[0][d] = -gradient[1][d] - gradient[2][d] - gradient[3][d];
        }
    }
};

} // namespace fem_example
