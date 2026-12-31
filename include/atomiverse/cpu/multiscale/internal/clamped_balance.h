/// @file cpu/multiscale/internal/clamped_balance.h
/// @brief Full-step energy and momentum balance with stationary supports.
#pragma once

#include <array>
#include <span>

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

enum class Support
{
    free,
    left,
    right
};

struct SiteChange
{
    Support support = Support::free;
    Vec3 displacement;                     ///< Step increment [length].
    Vec3 initial_velocity, final_velocity; ///< Full-step values [length/time].
    Vec3 initial_force, final_force;       ///< Internal forces before clamping [energy/length].
    double potential_change{};             ///< Unweighted site energy increment [energy].
};

struct ClampedBalance
{
    double kinetic_change{}, potential_change{};
    Vec3 momentum_change;
    std::array<Vec3, 2> reaction_before, reaction_after, impulse; ///< Left, then right. Trapezoidal impulses.
    double energy_residual{};                                     ///< Kinetic plus potential change minus heat.
    Vec3 momentum_residual;                                       ///< Momentum change minus support and bath impulses.
};

/// @brief Account for one step with no external loads other than the supports and bath.
/// @param sites Nonempty material-order rows. Clamped sites have zero displacement and both velocities zero.
/// @param dt Positive time step [time].
/// @param kinetic_mass Common mass times the kinetic energy conversion [energy/velocity²].
/// @param heat Bath energy transferred to the sites [energy].
/// @param bath_impulse Bath impulse transferred to the sites [energy/velocity].
/// @return Signed changes and residuals in run units. An absent support contributes zero.
/// @throws std::invalid_argument For invalid inputs, moving supports or unrepresentable results.
[[nodiscard]] ClampedBalance clamped_balance(std::span<const SiteChange> sites, double dt, double kinetic_mass,
                                             double heat, const Vec3& bath_impulse);

} // namespace ATV::cpu::multiscale::internal
