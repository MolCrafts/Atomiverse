/// @file cpu/multiscale/internal/modal_projection.h
/// @brief Mass-orthogonal projection on a laterally uniform, periodic overlap.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/group_projection.h"
#include "atomiverse/cpu/multiscale/internal/overlap_weights.h"

namespace ATV::cpu::multiscale::internal
{

/// The sites and ordering match overlap_weights. Resolve all transverse modes
/// without storing the full interpolation matrix. Use disjoint spans and one
/// instance per concurrent call. Both operations reuse the instance's scratch.
class ModalProjection
{
  public:
    /// @param alpha Atomic fractions [1] in the 16 axial slabs, as in axial_weights.
    /// @param ny Number of fine sites along periodic y, even and in [4, 24].
    /// @param nz Number of fine sites along periodic z, even and in [4, 24].
    /// @throws std::invalid_argument For invalid geometry or unresolved whole-layer
    ///         rank, amplification or compatibility under the GroupProjection limits.
    ModalProjection(std::span<const double> alpha, int ny, int nz);

    /// Project velocities or accelerations in place. Return mass times each
    /// change (impulse or force). Preserve the atomic complement of the coarse space.
    void project(std::span<Vec3> atoms, std::span<Vec3> nodes, std::span<Vec3> atom_impulse,
                 std::span<Vec3> node_impulse);

    /// Write Hᵀ D (atoms − H nodes) per node, where D is the drop in atomic fraction.
    void residual(std::span<const Vec3> atoms, std::span<const Vec3> nodes, std::span<Vec3> result) const;

  private:
    struct Axis
    {
        explicit Axis(int fine);
        [[nodiscard]] long double restricted(int mode, int node_index) const;

        int n;
        std::vector<double> atom, node, eigen;
    };
    struct Stencil
    {
        std::array<int, 9> atoms, nodes;
    };
    void check_bounds(std::span<const GroupProjection::Bounds> bounds) const;
    void check_fields(std::span<const Vec3> atoms, std::span<const Vec3> nodes) const;
    void transform(std::span<const Vec3> in, int offset, int count, int factor);
    void scatter(std::span<Vec3> out, int offset, int count, int factor);

    Axis y_, z_;
    int modes_;
    AxialWeights weights_;
    std::vector<GroupProjection> blocks_;
    std::vector<int> index_;
    std::vector<Vec3> field_, impulse_, work_;
    mutable std::vector<Vec3> physical_;
    std::vector<Stencil> stencil_;
};

} // namespace ATV::cpu::multiscale::internal
