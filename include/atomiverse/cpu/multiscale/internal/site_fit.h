/// @file cpu/multiscale/internal/site_fit.h
/// @brief Fit one simultaneous site snapshot to free nodes while preserving all six momenta.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Fit equal-mass site velocities by least squares with six momentum constraints.
/// @param weights Row-major free map H with m columns. Zero rows are fixed at reference.
/// @param modes Zero to three orthonormal site columns B, stored consecutively and orthogonal to H.
/// @param reference One undeformed position [Å] per site.
/// @param restored Positions [Å] at which the fitted site velocities carry momentum.
/// @param positions Original positions [Å] defining the target angular momentum.
/// @param velocities Original velocities [Å/fs] defining both target momenta.
/// @param atom_mass Common site mass [eV fs²/Å²].
/// @return The m free rates w followed by the modal rates z [Å/fs]. Reconstruct H w and B z
/// separately in column order, rounding each product and sum to double, then add. Each
/// momentum error at the physical origin must be below 1e−9 [eV fs/Å and eV fs]. The
/// squared site speeds must sum to ‖H w‖² + ‖z‖² within 1e−12 Å²/fs².
/// @throws std::invalid_argument For invalid fields, moving clamps, ill-conditioned map or
/// moment constraints, unresolved balance or kinetic split, or more than 2²⁰ entries in the combined map.
[[nodiscard]] std::vector<Vec3> fit_site_rates(std::span<const double> weights, std::span<const double> modes,
                                               std::span<const Vec3> reference, std::span<const Vec3> restored,
                                               std::span<const Vec3> positions, std::span<const Vec3> velocities,
                                               double atom_mass);

/// Fixed, small displacement map H and lumped masses. Both H and the six constraints in
/// orthonormal site coordinates require a singular value ratio above 1e−6 (plus roundoff).
class SiteFit
{
  public:
    /// Copy the site and node references [Å] and masses [eV fs²/Å²]. The row-major
    /// weights map free nodes to all sites. Zero rows denote clamped sites. At least
    /// three free nodes, no more nodes than sites and at most 2²⁰ entries are supported.
    SiteFit(std::span<const double> weights, std::span<const Vec3> reference, std::span<const Vec3> nodes,
            std::span<const double> mass, double atom_mass);

    /// Minimize the site displacement [Å] and velocity [Å/fs] residuals. Require each
    /// momentum and angular momentum error at the physical origin to be below 1e−9
    /// [eV fs/Å and eV fs]. Outputs may overlap inputs but must be mutually disjoint.
    /// Uses private scratch space and writes neither result on failure.
    void fit(std::span<const Vec3> positions, std::span<const Vec3> velocities, std::span<Vec3> displacement,
             std::span<Vec3> velocity);

  private:
    void constrain(std::span<const Vec3> positions, std::span<const Vec3> velocities);

    double atom_mass_;
    std::vector<Vec3> reference_, nodes_, displacement_, velocity_;
    std::vector<double> mass_;
    std::vector<bool> fixed_;
    std::vector<long double> basis_, transform_, constraints_, modes_;
};

} // namespace ATV::cpu::multiscale::internal
