/// @file cpu/multiscale/internal/thermal_contact.cpp
/// @brief Energy, momentum and entropy balance of an atomic thermal contact.
#include "atomiverse/cpu/multiscale/internal/thermal_contact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/internal/thermal_mode.h"
#include "atomiverse/cpu/multiscale/internal/thermal_star.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
double mode_temperature(std::span<const Vec3> residual, double mass, double capacity)
{
    long double sum = 0;
    for (const auto& v : residual)
    {
        for (int d = 0; d < 3; ++d)
            sum += static_cast<long double>(v[d]) * v[d];
    }
    const auto temperature = static_cast<double>(0.5L * mass * sum / capacity);
    if (!std::isfinite(temperature) || temperature <= 0)
        throw std::invalid_argument("unresolved thermal mode temperature");
    return temperature;
}

long double log_ratio(long double after, long double before)
{
    const long double delta = after - before;
    return std::abs(delta) < before / 2 ? std::log1p(delta / before) : std::log(after) - std::log(before);
}
} // namespace

ThermalContact thermal_contact(std::span<const Vec3> positions, std::span<const Vec3> velocities,
                               std::span<const double> capacities, std::span<const double> temperatures,
                               std::span<const double> weights, double conductance, double kinetic_mass,
                               double boltzmann)
{
    if (!std::isfinite(kinetic_mass) || kinetic_mass <= 0 || !std::isfinite(boltzmann) || boltzmann <= 0)
        throw std::invalid_argument("expected positive finite kinetic mass and Boltzmann constant");
    const auto residual = thermal_mode(positions, velocities);
    // Three translations, three rotations and three in-plane strain rates do not carry heat.
    const double capacity = 0.5 * (3.0 * velocities.size() - 9) * boltzmann;
    if (!std::isfinite(capacity) || capacity <= 0)
        throw std::invalid_argument("unresolved thermal mode capacity");
    const double initial = mode_temperature(residual, kinetic_mass, capacity);
    std::vector<double> c{capacity};
    std::vector<double> t{initial};
    c.insert(c.end(), capacities.begin(), capacities.end());
    t.insert(t.end(), temperatures.begin(), temperatures.end());
    const auto out = thermal_star(c, t, weights, conductance);
    ThermalContact result{{velocities.begin(), velocities.end()}, {out.begin() + 1, out.end()}, 0, initial, out[0], 0};
    if (conductance == 0)
        return result;

    // Rationalizing sqrt(T'/T)-1 also resolves small exchanges near equilibrium.
    const long double ratio = static_cast<long double>(out[0]) / initial;
    const long double factor = std::sqrt(ratio);
    const long double gain = (ratio - 1) / (factor + 1);
    std::array<long double, 3> impulse{};
    std::array<long double, 3> moment{};
    long double heat = 0;
    long double radius = 0;
    for (std::size_t i = 0; i < velocities.size(); ++i)
    {
        std::array<long double, 3> offset{};
        std::array<long double, 3> dv{};
        for (int d = 0; d < 3; ++d)
        {
            const long double v = velocities[i][d];
            // Under strong cooling, forming the gain can round it to -1.
            const long double r = residual[i][d];
            const auto next = static_cast<double>(factor < 0.5L ? (v - r) + factor * r : v + gain * r);
            result.velocities[i][d] = next;
            // Measure the actual change after rounding the updated velocities.
            dv[d] = next - v;
            heat += dv[d] * (next + v);
            impulse[d] += dv[d];
            offset[d] = static_cast<long double>(positions[i][d]) - positions[0][d];
            radius = std::max(radius, std::abs(offset[d]));
        }
        for (int d = 0; d < 3; ++d)
            moment[d] += offset[(d + 1) % 3] * dv[(d + 2) % 3] - offset[(d + 2) % 3] * dv[(d + 1) % 3];
    }
    result.heat = static_cast<double>(0.5L * kinetic_mass * heat);
    long double entropy = 0;
    long double solid_heat = 0;
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        entropy += c[i] * log_ratio(out[i], t[i]);
        if (i > 0)
            solid_heat += c[i] * (static_cast<long double>(out[i]) - t[i]);
    }
    result.entropy = static_cast<double>(entropy);

    constexpr long double tolerance = 1e-10L;
    // Total heat alone cannot detect a small final residual lost in a large drift.
    const double stored = mode_temperature(thermal_mode(positions, result.velocities), kinetic_mass, capacity);
    if (!(std::abs(stored - out[0]) < tolerance * out[0]))
        throw std::invalid_argument("unresolved stored thermal velocity");

    // Normalize by thermal energy and speed. A local moment origin removes translation.
    const long double energy = static_cast<long double>(capacity) * std::max(out[0], initial);
    const long double speed = std::sqrt(2 * energy / kinetic_mass);
    const long double mode_heat = capacity * (static_cast<long double>(out[0]) - initial);
    if (!std::isfinite(result.heat) || !std::isfinite(result.entropy) ||
        !(std::abs(result.heat - mode_heat) < tolerance * energy &&
          std::abs(result.heat + solid_heat) < tolerance * energy && entropy >= -tolerance * capacity))
        throw std::invalid_argument("unresolved thermal contact balance");
    for (int d = 0; d < 3; ++d)
    {
        if (!(std::abs(impulse[d]) < tolerance * speed && std::abs(moment[d]) < tolerance * speed * radius))
            throw std::invalid_argument("unresolved thermal contact momentum");
    }
    return result;
}

} // namespace ATV::cpu::multiscale::internal
