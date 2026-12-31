/// @file cpu/multiscale/internal/defect_overlay.h
/// @brief Sparse point, line and area transfer between triangulations of one planar disk.
#pragma once

#include "atomiverse/cpu/multiscale/internal/defect_mesh.h"

#include <cstddef>
#include <span>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

struct DefectWeight
{
    int row;       ///< Zero-based mesh row.
    double weight; ///< Dimensionless coefficient.
};

/// @brief Fixed geometric maps. Entries are unique and sorted by mesh row.
/// Queries throw std::out_of_range for an invalid index.
class DefectOverlay
{
  public:
    /// @throws std::invalid_argument For different boundaries or unresolved coverage.
    DefectOverlay(const DefectMesh& source, const DefectMesh& target);

    /// @return Source P1 nodal weights at the target node.
    [[nodiscard]] std::span<const DefectWeight> node(std::size_t target_node) const { return nodes_.at(target_node); }
    /// @return Source Whitney edge integrals along the canonical target edge.
    [[nodiscard]] std::span<const DefectWeight> edge(std::size_t target_edge) const { return edges_.at(target_edge); }
    /// @return Fractions of the source face area in each intersected target face.
    [[nodiscard]] std::span<const DefectWeight> face(std::size_t source_face) const { return faces_.at(source_face); }
    /// @return Target face containing the source centroid, breaking ties by sorted node triple.
    [[nodiscard]] int owner(std::size_t source_face) const { return owners_.at(source_face); }

  private:
    std::vector<std::vector<DefectWeight>> nodes_, edges_, faces_;
    std::vector<int> owners_;
};

} // namespace ATV::cpu::multiscale::internal
