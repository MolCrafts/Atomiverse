/// @file cpu/component/timestep_protocol.h
/// @brief TimestepProvider / TimestepConsumer — opt-in protocols that
///        pass the nuclear MD timestep on. CUDA-free header.
///
/// The integrator owns the clock. A component that must run on the same clock (a Car–Parrinello
/// electronic propagator, an extended-Lagrangian density propagator) is a `TimestepConsumer` and gets
/// the step from the integrator, a `TimestepProvider`. A participant inherits the protocol beside
/// `Component` and overrides the matching `as_*` accessor to return `this`.
/// `cpu::md::MD::install_defaults()` pushes the agreed dt to every consumer before any component
/// `build()` runs. Loops with no integrator (Evaluate, Minimize) push nothing; a consumer that needs a
/// dt then fails in its own `build()`.
#pragma once

#include "atomiverse/core/unit_system.h"

namespace ATV::cpu
{

/// @brief Supply side: a component that owns the MD integration step.
///
/// Implemented by the integrators (`VelocityVerlet`, `NVELimit`,
/// `NoseHooverNH`, `ParrinelloRahmanNPT`, `Brownian`).
/// Two providers publishing different values make the clock ambiguous and
/// `MD::build()` throws naming both.
class TimestepProvider
{
  public:
    virtual ~TimestepProvider() = default;

    /// @brief Nuclear MD timestep [run time]; must be finite and > 0.
    /// @return The integrator's own step size [run time].
    [[nodiscard]] virtual double timestep() const = 0;
};

/// @brief Demand side: a component/method that must know the nuclear dt.
///
/// Implemented by methods whose internal propagation shares the nuclear
/// clock (e.g. `cpu::gpw::GPWEvaluator` in `CarParrinello`).
class TimestepConsumer
{
  public:
    virtual ~TimestepConsumer() = default;

    /// @brief True when this consumer cannot run without a pushed dt
    ///        (e.g. `cpmd == true`). Gates the missing-provider throw.
    /// @return True to require a `TimestepProvider` in the same driver.
    [[nodiscard]] virtual bool timestep_required() const = 0;
    /// Fixed-unit electronic propagation and file clocks request fs. All
    /// classical consumers receive the selected run time unit.
    [[nodiscard]] virtual bool timestep_in_femtoseconds() const { return false; }

    /// @brief Can the interval change between completed steps?
    [[nodiscard]] virtual bool supports_adaptive_timestep() const { return true; }

    /// @brief Publish a run-unit interval using this consumer's clock.
    /// @param dt Interval in run time units.
    /// @param clock Bound unit conversions.
    void publish_timestep(double dt, const units::UnitSystem& clock)
    {
        if (timestep_in_femtoseconds())
        {
            if (clock.style == units::Style::lj)
                (void)clock.physical();
            dt = clock.time_from_femtoseconds.inverse(dt);
        }
        set_timestep(dt);
    }

    /// @brief Receive the integrator timestep before build or after a change.
    /// @param dt Nuclear MD timestep [run time units, or fs with `timestep_in_femtoseconds()`].
    /// @throws std::invalid_argument when dt is not finite and > 0.
    virtual void set_timestep(double dt) = 0;
};

} // namespace ATV::cpu
