/// @file cpu/multiscale/internal/thermal_step.h
/// @brief Frozen atomic contact followed by insulated solid conduction.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_contact.h"
#include "atomiverse/cpu/multiscale/internal/thermal_diffusion.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Both temperature fields cover the entire solid in mesh order.
struct ThermalStep
{
    ThermalContact contact;           // After exchange, before diffusion.
    std::vector<double> temperatures; // After diffusion.
};

/// @brief Exchange heat once on the given surface, then diffuse through the solid.
/// @param solid Fixed mesh and time step in run units.
/// @param surface Distinct zero-based solid node rows in the order of the contact weights.
/// @param positions Positions [length] of the equal-mass atoms.
/// @param velocities Velocities [length/time] in the same order.
/// @param temperatures Positive absolute temperatures of all solid nodes in mesh order.
/// @param weights Nonnegative conductance fractions summing to one.
/// @param conductance Total conductance integrated over the step [energy/temperature].
/// @param kinetic_mass Mass per atom times the kinetic energy conversion [energy/velocity²].
/// @param boltzmann Boltzmann constant [energy/temperature].
/// @return Contact result and diffused temperatures, leaving all inputs unchanged.
/// @throws std::invalid_argument For an invalid map or a failed contact or diffusion step.
[[nodiscard]] ThermalStep thermal_step(const ThermalDiffusion& solid, std::span<const int> surface,
                                       std::span<const Vec3> positions, std::span<const Vec3> velocities,
                                       std::span<const double> temperatures, std::span<const double> weights,
                                       double conductance, double kinetic_mass, double boltzmann);

} // namespace ATV::cpu::multiscale::internal
