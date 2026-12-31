/// @file cpu/multiscale/internal/thermal_diffusion.h
/// @brief Insulated transient conduction on a fixed mesh of trilinear bricks.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Reuse the dense backward Euler factor for a small solid at fixed time step.
/// All nodes are thermally free, including nodes held against displacement.
class ThermalDiffusion
{
  public:
    /// @param nodes Reference positions [length].
    /// @param cells Eight zero-based node rows per linear brick in element order.
    /// @param volumetric_capacity Heat capacity per volume [energy/temperature/length³].
    /// @param conductivity Isotropic conductivity [energy/time/length/temperature].
    /// @param dt Positive step duration [time]. Reduce it if roundoff in a scaled
    ///           conduction row would obscure the corresponding nodal storage.
    /// @throws std::invalid_argument For invalid data or an unresolved factorization.
    ThermalDiffusion(std::span<const Vec3> nodes, std::span<const std::array<int, 8>> cells, double volumetric_capacity,
                     double conductivity, double dt);

    /// @return Lumped heat capacities [energy/temperature] in node order.
    [[nodiscard]] std::span<const double> capacities() const { return capacities_; }

    /// @brief Return the stored thermal energy relative to zero absolute temperature.
    /// @param temperatures Positive absolute temperatures in node order.
    /// @return Sum of capacity times temperature [energy].
    /// @throws std::invalid_argument For invalid temperatures or unrepresentable energy.
    [[nodiscard]] double energy(std::span<const double> temperatures) const;

    /// @brief Advance one step without changing the input.
    /// @param temperatures Positive absolute temperatures in node order.
    /// @return Updated absolute temperatures in node order.
    /// @throws std::invalid_argument For invalid data, nonpositive output or failed heat balance.
    [[nodiscard]] std::vector<double> advance(std::span<const double> temperatures) const;

  private:
    std::vector<double> capacities_, stiffness_;
    std::vector<long double> lower_;
    double dt_;
};

} // namespace ATV::cpu::multiscale::internal
