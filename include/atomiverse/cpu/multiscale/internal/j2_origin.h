/// @file cpu/multiscale/internal/j2_origin.h
/// @brief Initialize a hot solid at the instant of projection.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/j2_brick.h"
#include "atomiverse/cpu/multiscale/internal/remap_energy.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Treatment of plastic flow in the initial projection.
enum class InitialFlow
{
    Elastic, ///< Reject a projection that requires plastic flow.
    Return   ///< Take one radial return from virgin material.
};

/// @brief A complete candidate initial state. Plastic dissipation remains outside the bath.
struct J2Start
{
    std::vector<J2Cell> cells; ///< Trial states in connectivity order.
    double elastic;            ///< Strain energy before plastic flow [eV].
    double stored;             ///< Elastic plus hardening energy after the return [eV].
    double dissipation;        ///< Energy dissipated by yielding [eV].
    double projected_heat;     ///< Heat left by elastic projection [eV].
    double heat;               ///< Heat after plastic release and geometric preload [eV].
    double temperature;        ///< Uniform initial temperature [K].
};

/// @brief Project a snapshot once onto a trilinear solid. No accepted history or clock is advanced.
class J2Origin
{
  public:
    /// @param nodes Reference node coordinates [angstrom]. Inputs may expire after construction.
    /// @param cells Unique bricks in LinearHexahedron order, covering all nodes.
    /// @param young Positive Young's modulus [eV/angstrom^3].
    /// @param poisson Poisson ratio in (-1, 0.5).
    /// @param yield Positive initial yield stress [eV/angstrom^3].
    /// @param hardening Positive isotropic hardening modulus [eV/angstrom^3].
    /// @throws std::invalid_argument For invalid material, connectivity or geometry.
    J2Origin(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells, double young, double poisson,
             double yield, double hardening);

    /// @param displacement Projected displacements for all nodes, including supports [angstrom].
    /// @param energy Potential, work and kinetic terms of the projection [eV].
    /// @param capacities Positive heat capacities for all nodes, including supports [eV/K].
    /// @param mode Initial plastic flow policy.
    /// @return Candidate at the projection time, starting from zero strain and zero history.
    /// @throws std::invalid_argument For invalid inputs, forbidden flow or an unresolved energy balance.
    [[nodiscard]] J2Start trial(std::span<const Vec3> displacement, const RemapEnergy& energy,
                                std::span<const double> capacities, InitialFlow mode) const;

  private:
    J2Increment material_;
    double bulk_, shear_, hardening_;
    std::vector<Vec3> nodes_;
    std::vector<std::array<int, 8>> cells_;
    std::vector<J2Brick> bricks_;
};

} // namespace ATV::cpu::multiscale::internal
