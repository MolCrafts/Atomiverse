/// @file cpu/multiscale/internal/brick_embedding.h
/// @brief Signed trilinear displacement and force transfer on a rectilinear grid.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Fixed mechanical embedding H. Calls reuse private storage and require exclusive access.
/// Inputs may overlap outputs. A failed call leaves the output unchanged.
class BrickEmbedding
{
  public:
    /// @brief Extend the outer cells by up to 5% of their widths, with row absolute sums at most 1.2.
    /// @param axes Strictly increasing x, y and z coordinates [length]. Node order is x fastest, then y, then z.
    /// @param sites Nonempty sequence of reference positions [length]. Both inputs may expire after construction.
    /// @throws std::invalid_argument For invalid axes, dimensions or site positions.
    BrickEmbedding(const std::array<std::span<const double>, 3>& axes, std::span<const Vec3> sites);

    /// @return Total number of grid nodes, including supports.
    [[nodiscard]] std::size_t nodes() const { return columns_.size(); }
    /// @return Reference positions in site order [length].
    [[nodiscard]] std::span<const Vec3> reference() const { return reference_; }

    /// @brief Extract the final free columns of H for a small dense fit.
    /// @param grid All undeformed grid nodes in the original x-fastest order [length].
    /// @param count Number of free nodes after the clamped prefix.
    /// @return Row-major site-by-free-node weights, at most 2²⁰ entries.
    /// @throws std::invalid_argument For a grid mismatch, invalid dimensions or unresolved weights.
    [[nodiscard]] std::vector<double> free_weights(std::span<const Vec3> grid, std::size_t count) const;

    /// @brief Apply H without adding the reference positions.
    /// @param nodes Displacements in grid order [length].
    /// @param sites Overwritten site displacements [length].
    /// @throws std::invalid_argument For invalid dimensions, nonfinite inputs or unrepresentable results.
    void interpolate(std::span<const Vec3> nodes, std::span<Vec3> sites);

    /// @brief Apply the transpose of H, retaining all support reactions.
    /// @param sites Forces in site order [force].
    /// @param nodes Overwritten nodal forces [force].
    /// @throws std::invalid_argument For invalid dimensions, nonfinite inputs or unrepresentable results.
    void scatter(std::span<const Vec3> sites, std::span<Vec3> nodes);

  private:
    struct Entry
    {
        std::size_t index;
        long double weight;
    };
    std::array<std::vector<double>, 3> axes_;
    std::vector<std::array<Entry, 8>> rows_;
    std::vector<std::vector<Entry>> columns_;
    std::vector<Vec3> reference_, buffer_;
};

} // namespace ATV::cpu::multiscale::internal
