/// @file cpu/multiscale/internal/slab_elasticity.h
/// @brief Elastic forces on a coarse slab of a unit lattice.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// Node spacing 2, density and Lamé constants 1 in reduced lattice units.
/// Free ends along x, periodic in y and z. The (beta.size() + 1) × ny × nz
/// nodes are ordered with z varying fastest, then y.
class SlabElasticity
{
  public:
    /// @param beta Solid fractions [1e-5, 1] of 1 to 136 consecutive coarse layers.
    /// @param ny Number of coarse nodes along y, in [2, 12].
    /// @param nz Number of coarse nodes along z, in [2, 12].
    /// @param blend Lattice share a in (1 − a) K_hex + a K_lattice, in [0, 4].
    /// @param longitudinal Curvature weight parallel to the difference axis, in [0, 1].
    /// @param transverse Curvature weight normal to that axis, in [0, 0.5].
    /// @throws std::invalid_argument For nonfinite or out-of-range parameters.
    /// Stability of the selected combination is the caller's responsibility.
    SlabElasticity(std::span<const double> beta, int ny, int nz, double blend, double longitudinal, double transverse);

    /// @return Lumped masses in node order [unit atom mass].
    [[nodiscard]] std::span<const double> masses() const { return mass_; }

    /// @brief Evaluate the quadratic potential without allocating on success.
    /// @param displacement Nodal displacements [lattice spacing].
    /// @param force Separate output for the negative energy gradient [reduced force].
    /// @return Elastic energy [reduced energy].
    /// @throws std::invalid_argument For wrong sizes, overlapping spans or nonfinite input.
    /// @throws std::overflow_error For nonfinite results. Errors leave force unchanged.
    double evaluate(std::span<const Vec3> displacement, std::span<Vec3> force);

  private:
    void add_curvature(std::span<const Vec3> displacement, int n, int axis, int prev, int next, double weight,
                       long double& energy);
    double cell_energy(std::span<const Vec3> displacement, int x, int n, int dy, int dz);

    int ny_, nz_;
    double longitudinal_, transverse_;
    std::vector<double> beta_, mass_;
    std::array<std::array<double, 9>, 28> blocks_{};
    std::vector<Vec3> work_;
};

} // namespace ATV::cpu::multiscale::internal
