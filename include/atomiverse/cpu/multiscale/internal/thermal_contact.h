/// @file cpu/multiscale/internal/thermal_contact.h
/// @brief Heat exchange between an equal-mass atomic patch and solid nodes.
#pragma once

#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Result of one frozen contact interval, in the input order and unit system.
struct ThermalContact
{
    std::vector<Vec3> velocities;
    std::vector<double> temperatures;
    double heat;                                   // Kinetic energy gained by the atoms.
    double initial_temperature, final_temperature; // Atomic thermal mode.
    double entropy;                                // Total increment [energy/temperature].
};

/// @brief Exchange heat by rescaling the thermal velocity residual alone.
/// @param positions Positions [length] of at least four equal-mass atoms.
/// @param velocities Velocities [length/time] in the same order.
/// @param capacities Positive nodal heat capacities [energy/temperature].
/// @param temperatures Positive absolute nodal temperatures.
/// @param weights Nonnegative nodal conductance fractions, summing to one.
/// @param conductance Total integrated conductance [energy/temperature].
/// @param kinetic_mass Mass per atom times the kinetic energy conversion [energy/velocity²].
/// @param boltzmann Boltzmann constant in run units [energy/temperature].
/// @return Updated velocities, nodal temperatures and exchange balance.
/// @throws std::invalid_argument For invalid inputs, an unresolved mode or a failed balance check.
[[nodiscard]] ThermalContact thermal_contact(std::span<const Vec3> positions, std::span<const Vec3> velocities,
                                             std::span<const double> capacities, std::span<const double> temperatures,
                                             std::span<const double> weights, double conductance, double kinetic_mass,
                                             double boltzmann);

} // namespace ATV::cpu::multiscale::internal
