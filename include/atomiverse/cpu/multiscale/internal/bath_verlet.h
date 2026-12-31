/// @file cpu/multiscale/internal/bath_verlet.h
/// @brief One velocity Verlet step with an optional Ornstein-Uhlenbeck bath.
#pragma once

#include "atomiverse/core/vec3.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief B-A-O-A stages for a free site, before recomputing the force.
struct BathDrift
{
    Vec3 before;   ///< Velocity entering the bath [length/time].
    Vec3 midpoint; ///< Position at the bath update [length].
    Vec3 after;    ///< Velocity leaving the bath [length/time].
    Vec3 endpoint; ///< Position for the new force [length].
    double heat{}; ///< Kinetic energy gained from the bath [energy].
    Vec3 impulse;  ///< Momentum gained from the bath [energy/velocity].
};

/// @brief BAOAB splitting in consistent dynamical units with caller-supplied noise.
class BathVerlet
{
  public:
    /// @param dt Positive step [time].
    /// @param kinetic_mass Positive site mass times the kinetic conversion factor [energy/velocity²].
    /// @param friction Nonnegative damping rate [1/time]. Zero selects a single Verlet drift.
    /// @param thermal_energy Nonnegative kBT [energy].
    /// @throws std::invalid_argument For invalid parameters or unrepresentable coefficients.
    BathVerlet(double dt, double kinetic_mass, double friction, double thermal_energy);

    /// @brief Apply the initial half kick, drift and bath update.
    /// @param position Initial position [length].
    /// @param velocity Initial velocity [length/time].
    /// @param force Initial force [energy/length].
    /// @param normal Three independent standard normal samples, dimensionless.
    /// @return The intermediate states, endpoint and exchange with the bath alone.
    /// @throws std::invalid_argument For nonfinite inputs or stages, or unrepresentable heat or impulse.
    [[nodiscard]] BathDrift drift(const Vec3& position, const Vec3& velocity, const Vec3& force,
                                  const Vec3& normal) const;

    /// @brief Apply the last half kick.
    /// @param after Velocity leaving the bath [length/time].
    /// @param force Recomputed force at the endpoint [energy/length].
    /// @return Final velocity [length/time].
    /// @throws std::invalid_argument For nonfinite inputs or results.
    [[nodiscard]] Vec3 finish(const Vec3& after, const Vec3& force) const;

  private:
    double dt_, mass_, kick_, decay_, noise_;
    bool coupled_;
};

} // namespace ATV::cpu::multiscale::internal
