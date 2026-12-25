/// @file bar.h
/// @brief A rectangular bar of tetrahedra along x, shared by the commands.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include "element.h"
#include "weak_form.h"

namespace fem_example {

struct Bar {
    double length, width; ///< [m]
    int along, across;    ///< brick cells, each cut into six tetrahedra

    double area() const { return width * width; }

    /// @brief The mesh for an element, with zeroed columns for the unknowns.
    ATV::cpu::Frame mesh(const Element& element,
                         std::span<const Unknown> unknowns) const {
        ATV::cpu::Frame frame;
        const int order = element.order();
        const int planes = order * along + 1, side = order * across + 1;
        frame.blocks.emplace("nodes", ATV::cpu::Block(planes * side * side));
        frame.blocks.emplace("elements",
                             ATV::cpu::Block(6 * along * across * across));
        auto& nodes = frame.block("nodes");
        for (const auto& column : kNodePosition)
            nodes.insert(column.key, {});
        for (const Unknown& unknown : unknowns) {
            nodes.insert(unknown.value.key, {});
            nodes.insert(unknown.load.key, {});
            nodes.insert(unknown.held.key, {.dtype = ATV::ColDType::Int});
        }
        frame.block("elements")
            .insert(kElementNodes.key,
                    {.dtype = ATV::ColDType::Int,
                     .cols = static_cast<int>(element.nodes().size())});

        for (int i = 0; i < planes; ++i)
            for (int j = 0; j < side; ++j)
                for (int k = 0; k < side; ++k) {
                    const int n = (i * side + j) * side + k;
                    frame.span(kNodePosition[0])[n] = length * i / (planes - 1);
                    frame.span(kNodePosition[1])[n] = width * j / (side - 1);
                    frame.span(kNodePosition[2])[n] = width * k / (side - 1);
                }
        // Kuhn's division: one tetrahedron per order of the three axes. Odd
        // orders are mirror images, so two of their corners change places.
        const auto element_nodes = frame.span(kElementNodes);
        int e = 0;
        for (int i = 0; i < along; ++i)
            for (int j = 0; j < across; ++j)
                for (int k = 0; k < across; ++k) {
                    std::array<int, 3> axes{0, 1, 2};
                    do {
                        std::array<Vec, 4> corner;
                        corner[0] = {double(i), double(j), double(k)};
                        for (int a = 0; a < 3; ++a) {
                            corner[a + 1] = corner[a];
                            corner[a + 1][axes[a]] += 1;
                        }
                        if ((axes[1] - axes[0] + 3) % 3 == 2)
                            std::swap(corner[2], corner[3]);
                        for (int a = 0; a < element_nodes.cols(); ++a) {
                            const Vec& at = element.nodes()[a];
                            std::array<int, 3> grid;
                            for (int d = 0; d < 3; ++d) {
                                double cell = corner[0][d];
                                for (int c = 0; c < 3; ++c)
                                    cell += at[c]
                                            * (corner[c + 1][d] - corner[0][d]);
                                grid[d] =
                                    static_cast<int>(std::lround(order * cell));
                            }
                            element_nodes(e, a) =
                                (grid[0] * side + grid[1]) * side + grid[2];
                        }
                        ++e;
                    } while (std::next_permutation(axes.begin(), axes.end()));
                }
        return frame;
    }

    /// @brief Hold an unknown at `value` on the plane where `axis` is zero.
    void hold(ATV::cpu::Frame& frame, const Unknown& unknown, int axis,
              double value) const {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            if (frame.span(kNodePosition[axis])[n] == 0) {
                frame.span(unknown.held)[n] = 1;
                frame.span(unknown.value)[n] = value;
            }
    }

    /// @brief Load an unknown with `flux` per area on the end x = length.
    void load(ATV::cpu::Frame& frame, const Element& element,
              const Unknown& unknown, double flux) const {
        const auto x = frame.span(kNodePosition[0]);
        const auto element_nodes = frame.span(kElementNodes);
        const double triangle = area() / (2 * across * across);
        for (int e = 0; e < frame.block("elements").rows(); ++e)
            for (const Face& face : element.faces())
                if (std::all_of(
                        face.begin(), face.end(), [&](const FaceNode& on) {
                            return x[element_nodes(e, on.node)] == length;
                        }))
                    for (const auto& [node, share] : face)
                        frame.span(unknown.load)[element_nodes(e, node)] +=
                            flux * triangle * share;
    }
};

} // namespace fem_example
