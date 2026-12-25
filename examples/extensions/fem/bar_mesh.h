/// @file bar_mesh.h
/// @brief A rectangular bar of tetrahedra along x, shared by the programs.
#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include "weak_form.h"

namespace fem_example {

struct Bar {
    double length, width; ///< [m]
    int along, across;    ///< brick cells, each cut into six tetrahedra

    double area() const { return width * width; }

    /// @brief The mesh, with zeroed columns for the given unknowns.
    ATV::cpu::Frame mesh(std::span<const Unknown> unknowns) const {
        ATV::cpu::Frame frame;
        const int side = across + 1;
        frame.blocks.emplace("nodes",
                             ATV::cpu::Block((along + 1) * side * side));
        frame.blocks.emplace("elements",
                             ATV::cpu::Block(6 * along * across * across));
        auto& nodes = frame.block("nodes");
        for (const auto& column : kPosition)
            nodes.insert(column.key, {});
        for (const Unknown& unknown : unknowns) {
            nodes.insert(unknown.value.key, {});
            nodes.insert(unknown.load.key, {});
            nodes.insert(unknown.held.key, {.dtype = ATV::ColDType::Int});
        }
        frame.block("elements")
            .insert(kElementNodes.key,
                    {.dtype = ATV::ColDType::Int, .cols = 4});

        const auto row = [side](const std::array<int, 3>& at) {
            return (at[0] * side + at[1]) * side + at[2];
        };
        for (int i = 0; i <= along; ++i)
            for (int j = 0; j < side; ++j)
                for (int k = 0; k < side; ++k) {
                    const int n = row({i, j, k});
                    frame.span(kPosition[0])[n] = length * i / along;
                    frame.span(kPosition[1])[n] = width * j / across;
                    frame.span(kPosition[2])[n] = width * k / across;
                }
        // Kuhn's division: one tetrahedron per order of the three axes. Odd
        // orders are mirror images, so two of their nodes change places.
        const auto element = frame.span(kElementNodes);
        int e = 0;
        for (int i = 0; i < along; ++i)
            for (int j = 0; j < across; ++j)
                for (int k = 0; k < across; ++k) {
                    std::array<int, 3> axes{0, 1, 2};
                    do {
                        std::array<int, 3> at{i, j, k};
                        element(e, 0) = row(at);
                        for (int a = 0; a < 3; ++a) {
                            ++at[axes[a]];
                            element(e, a + 1) = row(at);
                        }
                        if ((axes[1] - axes[0] + 3) % 3 == 2)
                            std::swap(element(e, 2), element(e, 3));
                        ++e;
                    } while (std::next_permutation(axes.begin(), axes.end()));
                }
        return frame;
    }

    /// @brief Hold an unknown at `value` on the plane where `axis` is zero.
    void hold(ATV::cpu::Frame& frame, const Unknown& unknown, int axis,
              double value) const {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            if (frame.span(kPosition[axis])[n] == 0) {
                frame.span(unknown.held)[n] = 1;
                frame.span(unknown.value)[n] = value;
            }
    }

    /// @brief Spread a flux (load per area) over the end face x = length.
    void load_end(ATV::cpu::Frame& frame, const Unknown& unknown,
                  double flux) const {
        const auto x = frame.span(kPosition[0]);
        const double triangle = area() / (2 * across * across);
        for (int e = 0; e < frame.block("elements").rows(); ++e) {
            std::vector<int> face;
            for (int a = 0; a < 4; ++a)
                if (const int n = frame.span(kElementNodes)(e, a);
                    x[n] == length)
                    face.push_back(n);
            if (face.size() == 3)
                for (const int n : face)
                    frame.span(unknown.load)[n] += flux * triangle / 3;
        }
    }
};

} // namespace fem_example
