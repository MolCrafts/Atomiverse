/// @file cpu/multiscale/internal/clamped_balance.cpp
#include "atomiverse/cpu/multiscale/internal/clamped_balance.h"

#include <cmath>
#include <stdexcept>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{

ClampedBalance clamped_balance(std::span<const SiteChange> sites, double dt, double kinetic_mass, double heat,
                               const Vec3& bath_impulse)
{
    if (sites.empty() || !(dt > 0 && std::isfinite(dt) && kinetic_mass > 0 && std::isfinite(kinetic_mass)))
        throw std::invalid_argument("Clamped balance requires sites, a positive time step and a positive kinetic mass");
    if (!(std::isfinite(heat) && std::isfinite(bath_impulse.x()) && std::isfinite(bath_impulse.y()) &&
          std::isfinite(bath_impulse.z())))
        throw std::invalid_argument("Expected finite bath heat and impulse");

    CompensatedSum squared_speed_change;
    CompensatedSum potential;
    std::array<CompensatedSum, 3> velocity_change;
    std::array<std::array<CompensatedSum, 3>, 2> before;
    std::array<std::array<CompensatedSum, 3>, 2> after;
    for (const auto& site : sites)
    {
        if (site.support != Support::free && site.support != Support::left && site.support != Support::right)
            throw std::invalid_argument("Unknown support in clamped balance");
        if (!std::isfinite(site.potential_change))
            throw std::invalid_argument("Expected finite site energy change");
        potential.add(site.potential_change);
        for (int d = 0; d < 3; ++d)
        {
            const long double v0 = site.initial_velocity[d];
            const long double v1 = site.final_velocity[d];
            if (!(std::isfinite(site.displacement[d]) && std::isfinite(v0) && std::isfinite(v1) &&
                  std::isfinite(site.initial_force[d]) && std::isfinite(site.final_force[d])))
                throw std::invalid_argument("Expected finite site displacement, velocities and forces");
            if (site.support == Support::free)
            {
                // Preserve both endpoints of the velocity and squared-speed differences.
                // Even a small endpoint may survive cancellation across sites or axes.
                velocity_change[d].add(v1);
                velocity_change[d].add(-v0);
                squared_speed_change.add_product(v1, v1);
                squared_speed_change.add_product(-v0, v0);
            }
            else
            {
                if (site.displacement[d] != 0 || v0 != 0 || v1 != 0)
                    throw std::invalid_argument("Clamped sites require zero displacement and zero endpoint velocities");
                const int side = site.support == Support::left ? 0 : 1;
                before[side][d].add(-site.initial_force[d]);
                after[side][d].add(-site.final_force[d]);
            }
        }
    }

    ClampedBalance result{};
    CompensatedSum kinetic;
    kinetic.add(squared_speed_change, 0.5L * kinetic_mass);
    result.kinetic_change = kinetic.value();
    result.potential_change = potential.value();
    kinetic.add(potential, 1);
    kinetic.add(-heat);
    result.energy_residual = kinetic.value();
    for (int d = 0; d < 3; ++d)
    {
        CompensatedSum momentum;
        momentum.add(velocity_change[d], kinetic_mass);
        result.momentum_change[d] = momentum.value();
        for (int side = 0; side < 2; ++side)
        {
            result.reaction_before[side][d] = before[side][d].value();
            result.reaction_after[side][d] = after[side][d].value();
            CompensatedSum impulse;
            impulse.add(before[side][d], 0.5L * dt);
            impulse.add(after[side][d], 0.5L * dt);
            result.impulse[side][d] = impulse.value();
            momentum.add(impulse, -1);
        }
        momentum.add(-bath_impulse[d]);
        result.momentum_residual[d] = momentum.value();
    }
    return result;
}

} // namespace ATV::cpu::multiscale::internal
