/// @file cpu/multiscale/internal/j2_brick.h
/// @brief Prescribed displacements on a trilinear solid with plastic history.
#pragma once

#include <array>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/multiscale/internal/j2_increment.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Candidate response of one cell. Only the integrated quantities carry the overlap weight.
struct J2Cell
{
    std::array<J2Point, 8> points; ///< Unweighted values in quadrature order, x fastest, then y, then z.
    std::array<Vec3, 8> force;     ///< Forces exerted by the cell on its nodes [energy/length].
    J2Energy energy{};             ///< Integrated storage, dissipation, remainders and work [energy].
};

/// @brief Standard small-strain Hex8 with eight fixed quadrature points.
class J2Brick
{
  public:
    /// @brief Cache physical gradients and volumes. The Bernstein orientation
    /// check is sufficient and can reject severely warped valid cells.
    /// @param position Reference positions in LinearHexahedron order [length].
    /// @throws std::invalid_argument For invalid or unresolved geometry.
    explicit J2Brick(const std::array<Vec3, 8>& position);

    /// @brief Evaluate one increment without committing the new history.
    /// @param material Small-strain material in the same energy and length units.
    /// @param before Accepted total nodal displacements [length].
    /// @param after Proposed total nodal displacements [length].
    /// @param accepted History in quadrature order, x fastest, then y, then z.
    /// @param weight Constant fraction of cell volume in [0, 1].
    /// @return Trial point states, nodal forces and energy balance.
    /// @throws std::exception For invalid data or unrepresentable results.
    [[nodiscard]] J2Cell trial(const J2Increment& material, const std::array<Vec3, 8>& before,
                               const std::array<Vec3, 8>& after, const std::array<J2History, 8>& accepted,
                               double weight) const;

  private:
    std::array<std::array<Vec3, 8>, 8> gradient_;
    std::array<double, 8> volume_{};
};

} // namespace ATV::cpu::multiscale::internal
