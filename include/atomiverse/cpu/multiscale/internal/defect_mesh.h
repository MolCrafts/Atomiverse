/// @file cpu/multiscale/internal/defect_mesh.h
/// @brief Oriented planar P1 triangulation and anti-plane dislocation charge.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

struct DefectSlip
{
    std::int64_t slip; ///< Nearest whole Burgers periods along the edge.
    double elastic;    ///< Remaining displacement in Burgers periods.
};

/// @brief A single triangulated disk viewed from +z, with canonical edges i -> j for i < j.
class DefectMesh
{
  public:
    /// @param points Distinct xy coordinates in node order [length].
    /// @param faces Counterclockwise triangles of zero-based node rows.
    /// @throws std::invalid_argument For invalid geometry, connectivity or index range.
    DefectMesh(std::span<const std::array<double, 2>> points, std::span<const std::array<int, 3>> faces);

    /// @return Original xy positions [length].
    [[nodiscard]] std::span<const std::array<double, 2>> points() const { return points_; }
    /// @return Original oriented faces in input order.
    [[nodiscard]] std::span<const std::array<int, 3>> faces() const { return faces_; }
    /// @return Canonical node pairs in lexicographic order.
    [[nodiscard]] std::span<const std::array<int, 2>> edges() const { return edges_; }
    /// @return Zero-based edge rows in local order 01, 12, 20 for each face.
    [[nodiscard]] std::span<const std::array<int, 3>> face_edges() const { return face_edges_; }
    /// @return Opposite face rows in local edge order, with -1 at the boundary.
    [[nodiscard]] std::span<const std::array<int, 3>> neighbors() const { return neighbors_; }

    /// @brief Split nodal differences into whole slips and elastic edge integrals.
    /// The caller has exclusive use of this instance. Both outputs change only on success.
    /// @param phase Anti-plane displacement at each node in Burgers periods. Require |phase| < 2^29,
    /// where the binary64 spacing is still below the 1e-7 branch guard.
    /// @param edges One result per canonical edge, oriented from the lower to the higher node row.
    /// @param charge Negative oriented slip sum per face [integer Burgers periods].
    /// @throws std::invalid_argument For mismatched sizes, unresolved phases or a difference
    /// within 1e-7 periods of a half-integer.
    void evaluate(std::span<const double> phase, std::span<DefectSlip> edges, std::span<int> charge);

  private:
    std::vector<std::array<double, 2>> points_;
    std::vector<std::array<int, 3>> faces_;
    std::vector<std::array<int, 2>> edges_;
    std::vector<std::array<int, 3>> face_edges_, neighbors_;
    std::vector<DefectSlip> scratch_;
};

} // namespace ATV::cpu::multiscale::internal
