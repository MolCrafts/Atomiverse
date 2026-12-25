/// @file tests/cpu/finite_element/mesh_helpers.h
/// @brief A unit cube of tetrahedra, shared by the finite-element tests.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/mesh.h"
#include "atomiverse/cpu/frame/frame.h"

namespace fem_test {

/// @brief The unit cube cut into six tetrahedra per cell, with zeroed columns
///        for the unknowns.
inline ATV::cpu::Frame cube(const ATV::cpu::fem::Element& element,
                            std::span<const ATV::cpu::fem::Unknown> unknowns,
                            int cells = 2) {
    using namespace ATV;
    using namespace ATV::cpu::fem;
    const int order = element.order(), side = order * cells + 1;
    cpu::Frame frame;
    frame.blocks.emplace("nodes", cpu::Block(side * side * side));
    frame.blocks.emplace("elements", cpu::Block(6 * cells * cells * cells));
    auto& nodes = frame.block("nodes");
    for (const auto& axis : kNodePosition)
        nodes.insert(axis.key, {.dtype = ColDType::Acc});
    for (const Unknown& unknown : unknowns) {
        nodes.insert(unknown.value.key, {.dtype = ColDType::Acc});
        nodes.insert(unknown.load.key, {.dtype = ColDType::Acc});
        nodes.insert(unknown.held.key, {.dtype = ColDType::Int});
    }
    frame.block("elements")
        .insert(kElementNodes.key,
                {.dtype = ColDType::Int,
                 .cols = static_cast<int>(element.nodes().size())});
    for (int n = 0; n < nodes.rows(); ++n) {
        const int grid[3] = {n / (side * side), n / side % side, n % side};
        for (int d = 0; d < 3; ++d)
            frame.span(kNodePosition[d])[n] = double(grid[d]) / (side - 1);
    }
    // Kuhn's division: one tetrahedron per order of the three axes. Odd
    // orders are mirror images, so two of their corners change places.
    const auto element_nodes = frame.span(kElementNodes);
    int e = 0;
    for (int cell = 0; cell < cells * cells * cells; ++cell) {
        std::array<int, 3> axes{0, 1, 2};
        do {
            std::array<Vec3, 4> corner;
            corner[0] = Vec3(cell / (cells * cells), cell / cells % cells,
                             cell % cells);
            for (int a = 0; a < 3; ++a) {
                corner[a + 1] = corner[a];
                corner[a + 1][axes[a]] += 1;
            }
            if ((axes[1] - axes[0] + 3) % 3 == 2)
                std::swap(corner[2], corner[3]);
            for (int a = 0; a < element_nodes.cols(); ++a) {
                const Vec3& at = element.nodes()[a];
                Vec3 grid = corner[0];
                for (int c = 0; c < 3; ++c)
                    grid = grid + (corner[c + 1] - corner[0]) * at[c];
                int node = 0;
                for (int d = 0; d < 3; ++d)
                    node = node * side
                           + static_cast<int>(std::lround(order * grid[d]));
                element_nodes(e, a) = node;
            }
            ++e;
        } while (std::next_permutation(axes.begin(), axes.end()));
    }
    return frame;
}

/// @brief Hold an unknown at `value` on the plane where `axis` is zero.
inline void hold(ATV::cpu::Frame& frame, const ATV::cpu::fem::Unknown& unknown,
                 int axis, double value) {
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
        if (frame.span(ATV::cpu::fem::kNodePosition[axis])[n] == 0) {
            frame.span(unknown.held)[n] = 1;
            frame.span(unknown.value)[n] = value;
        }
}

/// @brief Load an unknown with `flux` per area on the face x = 1.
inline void load(ATV::cpu::Frame& frame, const ATV::cpu::fem::Element& element,
                 const ATV::cpu::fem::Unknown& unknown, double flux,
                 int cells = 2) {
    using namespace ATV::cpu::fem;
    const auto x = frame.span(kNodePosition[0]);
    const auto element_nodes = frame.span(kElementNodes);
    const double triangle = 0.5 / (cells * cells);
    for (int e = 0; e < frame.block("elements").rows(); ++e)
        for (const Face& face : element.faces())
            if (std::all_of(face.begin(), face.end(), [&](const FaceNode& on) {
                    return x[element_nodes(e, on.node)] == 1;
                }))
                for (const auto& [node, share] : face)
                    frame.span(unknown.load)[element_nodes(e, node)] +=
                        flux * triangle * share;
}

} // namespace fem_test
