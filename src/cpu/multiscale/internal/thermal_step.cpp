/// @file cpu/multiscale/internal/thermal_step.cpp
/// @brief Map surface conductance fractions to mesh rows for one thermal step.
#include "atomiverse/cpu/multiscale/internal/thermal_step.h"

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::multiscale::internal
{

ThermalStep thermal_step(const ThermalDiffusion& solid, std::span<const int> surface, std::span<const Vec3> positions,
                         std::span<const Vec3> velocities, std::span<const double> temperatures,
                         std::span<const double> weights, double conductance, double kinetic_mass, double boltzmann)
{
    const auto capacities = solid.capacities();
    if (temperatures.size() != capacities.size() || surface.empty() || surface.size() > capacities.size() ||
        surface.size() != weights.size())
        throw std::invalid_argument("Expected one temperature per solid node and one weight per surface node");

    std::vector<bool> seen(capacities.size());
    std::vector<double> c(surface.size());
    std::vector<double> t(surface.size());
    for (std::size_t i = 0; i < surface.size(); ++i)
    {
        const int row = surface[i];
        if (row < 0 || static_cast<std::size_t>(row) >= capacities.size() || seen[row])
            throw std::invalid_argument("Expected distinct surface rows within the solid mesh");
        seen[row] = true;
        c[i] = capacities[row];
        t[i] = temperatures[row];
    }

    auto contact = thermal_contact(positions, velocities, c, t, weights, conductance, kinetic_mass, boltzmann);
    std::vector<double> field(temperatures.begin(), temperatures.end());
    for (std::size_t i = 0; i < surface.size(); ++i)
        field[surface[i]] = contact.temperatures[i];
    contact.temperatures = std::move(field);
    auto next = solid.advance(contact.temperatures);
    return {std::move(contact), std::move(next)};
}

} // namespace ATV::cpu::multiscale::internal
