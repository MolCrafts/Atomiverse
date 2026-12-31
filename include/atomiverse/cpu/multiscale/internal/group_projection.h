/// @file cpu/multiscale/internal/group_projection.h
/// @brief Mass-orthogonal constraints for a small, fixed atom–node interface.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// Minimize the mass norm of the correction subject to Hᵀ D (z_atom − H z_node) = 0.
/// D is a diagonal test weight. Rebuild when either mass array, D or H changes.
/// The caller checks position reproduction. The scaled constraint must have
/// σ_min/σ_max > 1e−5 plus a roundoff allowance of 8ε times the number of sites.
/// To control roundoff in individual velocities, the absolute row sums of the
/// mass-unscaled correction (taking absolute values before mode summation)
/// must not exceed 1e5. Reject also if this gain times machine epsilon
/// times the largest constraint support exceeds 1e−10. The correction
/// applied to [H; I] must have infinity norm at most 1e−10.
class GroupProjection
{
  public:
    /// Use the atomic masses as the test weights.
    /// @param atom_mass Positive masses of the participating atoms [mass].
    /// @param node_mass Positive lumped masses of the participating nodes [mass].
    /// @param weights Dimensionless H, one row per atom, one column per node, row major.
    GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                    std::span<const double> weights);

    /// Use one finite positive test_weight per atom for D. The inertial masses
    /// still determine the norm and the impulses. Both constructors require
    /// the constraints to remain resolved through assembly and scaling.
    GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                    std::span<const double> weights, std::span<const double> test_weight);

    /// Project velocities or accelerations in place. The last two spans receive
    /// mass times the correction (impulse or force). Use disjoint spans. Each
    /// instance holds its own workspace for repeated, allocation-free calls.
    void project(std::span<Vec3> atoms, std::span<Vec3> nodes, std::span<Vec3> atom_impulse,
                 std::span<Vec3> node_impulse);

    /// Write one weighted mismatch Hᵀ D (atoms − H nodes) per node to a separate span.
    void residual(std::span<const Vec3> atoms, std::span<const Vec3> nodes, std::span<Vec3> result) const;

  private:
    // The transverse decomposition needs the bounds of each block in its
    // original units. Ordinary projections need no extra persistent state.
    friend class ModalProjection;
    struct Bounds
    {
        double smallest, largest, gain, defect;
    };
    GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                    std::span<const double> weights, std::span<const double> test_weight, Bounds* bounds);
    void check_reproduction(std::span<const double> weights, Bounds* bounds);
    void check_fields(std::span<const Vec3> atoms, std::span<const Vec3> nodes) const;

    std::size_t node_count_;
    std::vector<double> sqrt_mass_, constraint_, basis_;
    std::vector<Vec3> correction_;
};

} // namespace ATV::cpu::multiscale::internal
