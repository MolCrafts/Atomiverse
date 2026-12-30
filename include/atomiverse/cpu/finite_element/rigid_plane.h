/// @file cpu/finite_element/rigid_plane.h
/// @brief Frictionless nodal contact with a fixed plane.
#pragma once

#include <array>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/finite_element/mesh.h"

namespace ATV::cpu::fem
{

/// @brief Required int32 mask. Set each node to 1 for contact or 0 to leave it unconstrained.
/// An explicit all-zero mask selects no nodes. An unset column is invalid.
inline constexpr auto kContactCandidate = node_column<int>("contact_candidate");

/// @brief Signed distance [m], contact force [N] and support force [N] on each node.
inline constexpr std::array kContactResults{node_column<AccReal>("contact_gap"), node_column<AccReal>("contact_fx"),
                                            node_column<AccReal>("contact_fy"),  node_column<AccReal>("contact_fz"),
                                            node_column<AccReal>("support_fx"),  node_column<AccReal>("support_fy"),
                                            node_column<AccReal>("support_fz")};

/// @brief A rigid obstacle permitting positions x with n·x ≥ h.
class RigidPlane
{
  public:
    /// @brief Normalize the normal, keeping the signed offset unchanged.
    /// @param normal Finite nonzero direction into the admissible half-space.
    /// @param offset Signed distance h from the origin along the unit normal [m].
    /// @throws std::invalid_argument for a zero normal or nonfinite data.
    RigidPlane(const Vec3& normal, double offset);

    /// @brief Read the direction of the contact force.
    /// @return Unit inward normal n.
    [[nodiscard]] const Vec3& normal() const { return normal_; }

    /// @brief Read the plane location.
    /// @return Signed offset h [m].
    [[nodiscard]] double offset() const { return offset_; }

  private:
    Vec3 normal_;
    double offset_;
};

} // namespace ATV::cpu::fem
