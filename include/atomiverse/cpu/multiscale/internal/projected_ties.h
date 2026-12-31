/// @file cpu/multiscale/internal/projected_ties.h
/// @brief A fixed atom–node projection on the current rows of a complete Frame.
#pragma once

#include <optional>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/internal/group_projection.h"

namespace ATV::cpu::multiscale::internal
{

/// Every participating node moves freely in three dimensions. The caller
/// keeps the mesh and ties fixed. Atom rows can move between calls.
class ProjectedTies
{
  public:
    /// @param frame Complete atoms with an index by tag, elastic nodes and ties.
    /// @param mass Lumped mass of every node [mass].
    ProjectedTies(const Frame& frame, std::span<const double> mass);

    /// Check the group moments of the current atom–surface gaps [mass × length].
    void check_positions(const Frame& frame);

    /// Project initial velocities on both sides [velocity].
    void project_velocities(Frame& frame);

    /// Add reactions to the atom forces and replace the node tie forces.
    /// @param frame Atom forces before projection, node loads and output [force].
    /// @param elastic_force Internal force −K u at every node, xyz interleaved [force].
    void project_forces(Frame& frame, std::span<const double> elastic_force);

  private:
    GroupProjection& resolve_(const Frame& frame);

    std::size_t node_count_;
    std::vector<TagInt> tag_;
    std::vector<int> row_, node_;
    std::vector<double> atom_mass_, node_mass_, weights_;
    std::optional<GroupProjection> projection_;
    std::vector<Vec3> atoms_, nodes_, atom_change_, node_change_;
};

} // namespace ATV::cpu::multiscale::internal
