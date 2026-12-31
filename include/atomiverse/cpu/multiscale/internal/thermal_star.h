/// @file cpu/multiscale/internal/thermal_star.h
/// @brief Temperature evolution of a frozen thermal contact graph.
#pragma once

#include <span>
#include <vector>

namespace ATV::cpu::multiscale::internal
{

/// @brief Solve C dT/dt = -L T for a small star of conductances held fixed over one interval.
/// @param capacities Positive heat capacities [energy/temperature], center first, then leaves.
/// @param temperatures Positive absolute temperatures in the same order.
/// @param weights Nonnegative conductance fractions of the leaves, summing to one.
/// @param conductance Total conductance integrated over the interval [energy/temperature].
/// @return Final temperatures, retaining the exact input on disconnected leaves.
/// @throws std::invalid_argument For invalid data or an unresolved range of thermal rates.
[[nodiscard]] std::vector<double> thermal_star(std::span<const double> capacities, std::span<const double> temperatures,
                                               std::span<const double> weights, double conductance);

} // namespace ATV::cpu::multiscale::internal
