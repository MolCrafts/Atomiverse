/// @file cpu/multiscale/internal/embedded_eam.cpp
#include "atomiverse/cpu/multiscale/internal/embedded_eam.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/multiscale/internal/site_fit.h"
#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
double kinetic(std::span<const Vec3> velocity, const auto& mass)
{
    CompensatedSum energy;
    for (std::size_t i = 0; i < velocity.size(); ++i)
    {
        CompensatedSum speed_squared;
        for (int d = 0; d < 3; ++d)
            speed_squared.add_product(velocity[i][d], velocity[i][d]);
        energy.add(speed_squared, .5L * mass(i));
    }
    return energy.value();
}

// A rounded intermediate can hide a tail past the finite limit or land
// exactly halfway between two doubles. Resolve those cases before publishing.
double response_value(const CompensatedSum& sum)
{
    constexpr double limit = std::numeric_limits<double>::max();
    const auto x = sum.extended_value();
    if (!(std::abs(x) <= limit))
        throw std::invalid_argument("Projected response overflow");
    auto result = static_cast<double>(x);
    if (x == result && std::abs(x) < limit)
        return result;

    const bool up = x > result || x == limit;
    const double neighbor = std::nextafter(result, up ? limit : -limit);
    const auto half = .5L * (neighbor - result);
    if (x - result == half)
    {
        CompensatedSum tail;
        tail.add(sum, 1);
        tail.add(-result);
        tail.add(-half);
        if ((up ? 1 : -1) * tail.extended_value() > 0)
        {
            if (neighbor == result)
                throw std::invalid_argument("Projected response overflow");
            result = neighbor;
        }
    }
    if (result == 0)
        throw std::invalid_argument("Projected response underflow");
    return result;
}
} // namespace

double projected_response(std::span<const double> stiffness, std::span<const Vec3> displacement, std::size_t held,
                          std::span<Vec3> forces)
{
    const auto nodes = displacement.size();
    if (!nodes || nodes > 256 || held > nodes || forces.size() != nodes || stiffness.size() != 9 * nodes * nodes)
        throw std::invalid_argument("Invalid projected response dimensions");
    for (std::size_t a = 0; a < nodes; ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(displacement[a][d]) || (a < held && displacement[a][d] != 0))
                throw std::invalid_argument("Expected finite displacements and fixed supports");
        }
    }

    const auto size = 3 * nodes;
    std::vector<Vec3> trial(nodes);
    CompensatedSum energy;
    for (std::size_t i = 0; i < size; ++i)
    {
        CompensatedSum row;
        for (std::size_t j = 0; j < size; ++j)
        {
            const double k = stiffness[i * size + j];
            if (!std::isfinite(k) || k != stiffness[j * size + i])
                throw std::invalid_argument("Expected a finite symmetric projected stiffness");
            row.add_product(k, displacement[j / 3][static_cast<int>(j % 3)]);
        }
        // Contract before rounding the nodal force. Opposing rows can cancel.
        energy.add(row, .5L * displacement[i / 3][static_cast<int>(i % 3)]);
        trial[i / 3][static_cast<int>(i % 3)] = -response_value(row);
    }
    const double value = response_value(energy);
    std::ranges::copy(trial, forces.begin());
    return value;
}

ProjectedHeat projected_heat(const EmbeddedProjection& projection, double elastic, std::span<const double> capacities)
{
    const auto nodes = capacities.size();
    const auto& energy = projection.energy;
    const auto& p = energy.potential;
    if (!nodes || nodes > 256 || projection.displacement.size() != nodes || projection.velocity.size() != nodes ||
        p.rule != Preload::Objective || !(energy.atom_kinetic >= 0 && energy.node_kinetic >= 0 && elastic >= 0))
        throw std::invalid_argument("Invalid elastic projection or preload");

    CompensatedSum capacity;
    for (std::size_t i = 0; i < nodes; ++i)
    {
        if (!(capacities[i] > 0 && std::isfinite(capacities[i])))
            throw std::invalid_argument("Expected positive nodal heat capacities including supports");
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(projection.displacement[i][d]) || !std::isfinite(projection.velocity[i][d]))
                throw std::invalid_argument("Expected finite projected fields");
        }
        capacity.add(capacities[i]);
    }

    // The geometric term can be negative. Only the complete balance must be positive.
    constexpr double roundoff = 128 * std::numeric_limits<double>::epsilon();
    CompensatedSum balance;
    CompensatedSum excess;
    for (double term : {energy.atom_kinetic, -energy.node_kinetic, p.original, -p.mapped, p.lower, -p.reference,
                        p.preload_work, -p.geometric, -elastic})
    {
        balance.add(term);
        excess.add_product(-roundoff, std::abs(term));
    }
    const double heat = response_value(balance);
    excess.add(heat);
    if (!(heat > 1e-9 && excess.extended_value() > 0))
        throw std::invalid_argument("Nonpositive or unresolved projected heat");

    const double temperature = heat / response_value(capacity);
    if (!(temperature > 0 && std::isfinite(temperature)))
        throw std::invalid_argument("Invalid projected temperature");

    // Check the energy carried by all nodes, including the tails of the capacity sum.
    CompensatedSum error;
    CompensatedSum allowance;
    error.add(capacity, temperature);
    error.add(-heat);
    allowance.add_product(roundoff, heat);
    allowance.add(error, error.extended_value() < 0 ? 1 : -1);
    if (allowance.extended_value() < 0)
        throw std::invalid_argument("Unresolved projected temperature");
    return {heat, temperature};
}

EmbeddedEAM::EmbeddedEAM(BrickEmbedding embedding, EAMPotential potential, int upper_count, double cutoff, double width,
                         int capacity, Preload rule)
    : embedding_(std::move(embedding)),
      difference_(potential, embedding_.reference(), upper_count, cutoff, width, capacity, rule),
      lower_(embedding_.reference().size()), forces_(lower_.size() + upper_count)
{
}

std::vector<double> EmbeddedEAM::slow_stiffness(std::span<const Vec3> grid) const
{
    const auto nodes = embedding_.nodes();
    return difference_.slow_stiffness(embedding_.free_weights(grid, nodes), nodes);
}

EmbeddedProjection EmbeddedEAM::project(std::span<const Vec3> nodes, std::span<const double> free_mass,
                                        double atom_mass, std::span<const Vec3> original,
                                        std::span<const Vec3> velocities, std::span<const Vec3> upper)
{
    const auto count = free_mass.size();
    const auto weights = embedding_.free_weights(nodes, count);
    SiteFit fit(weights, embedding_.reference(), nodes.last(count), free_mass, atom_mass);
    EmbeddedProjection result;
    result.displacement.assign(nodes.size(), Vec3::zeros());
    result.velocity.assign(nodes.size(), Vec3::zeros());
    const auto free_velocity = std::span(result.velocity).last(count);
    fit.fit(original, velocities, std::span(result.displacement).last(count), free_velocity);
    embedding_.interpolate(result.displacement, lower_);
    result.energy.potential = difference_.remap(original, lower_, upper);
    result.energy.atom_kinetic = kinetic(velocities, [atom_mass](std::size_t) { return atom_mass; });
    result.energy.node_kinetic = kinetic(free_velocity, [&](std::size_t i) { return free_mass[i]; });
    return result;
}

double EmbeddedEAM::evaluate(std::span<const Vec3> displacement, std::span<const Vec3> upper,
                             std::span<Vec3> node_forces, std::span<Vec3> atom_forces)
{
    if (displacement.size() != embedding_.nodes() || node_forces.size() != displacement.size() ||
        upper.size() != forces_.size() - lower_.size() || atom_forces.size() != upper.size())
        throw std::invalid_argument("EmbeddedEAM needs one displacement or position and one force per node and atom");
    const std::less<> before;
    if (before(node_forces.data(), atom_forces.data() + atom_forces.size()) &&
        before(atom_forces.data(), node_forces.data() + node_forces.size()))
        throw std::invalid_argument("EmbeddedEAM needs disjoint nodal and atomic force arrays");

    embedding_.interpolate(displacement, lower_);
    const double energy = difference_.evaluate(lower_, upper, forces_);
    // Scatter validates the entire nodal result before publishing it.
    const std::span<const Vec3> force = forces_;
    embedding_.scatter(force.first(lower_.size()), node_forces);
    std::ranges::copy(force.subspan(lower_.size()), atom_forces.begin());
    return energy;
}

} // namespace ATV::cpu::multiscale::internal
