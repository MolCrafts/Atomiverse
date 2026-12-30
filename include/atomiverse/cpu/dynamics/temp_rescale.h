/// @file cpu/dynamics/temp_rescale.h
/// @brief Periodic deterministic temperature control.
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/thermostat.h"

#include <optional>
#include <utility>

namespace ATV::cpu::md
{

/// @brief Rescale all owned velocities after integration when the global
/// temperature differs from the target by more than the window.
///
/// Uses the constraint-adjusted DOF and the full kinetic energy, including
/// centre-of-mass motion. Keep scalar reductions at every step. Bath energy
/// accumulates on the Frame as minus the change in kinetic energy.
class TempRescale final : public cpu::Thermostat
{
  public:
    /// @brief Select a constant target or a linear ramp.
    /// @param every Positive interval in completed MD steps.
    /// @param T_start Initial target [run temperature units].
    /// @param T_stop Final target [run temperature units].
    /// @param window Nonnegative tolerance [run temperature units].
    /// @param fraction Positive dimensionless fraction of the deviation to correct.
    TempRescale(BigInt every, double T_start, double T_stop, double window, double fraction);

    /// @brief Set the absolute ramp span before running with unequal targets.
    /// @param first Completed step at the initial target.
    /// @param last Completed step at the final target, greater than first.
    void set_run_span(BigInt first, BigInt last);

    /// @return Interval in completed steps.
    [[nodiscard]] BigInt every() const noexcept { return every_; }
    /// @return Initial target [run temperature units].
    [[nodiscard]] double T_start() const noexcept { return start_; }
    /// @return Final target [run temperature units].
    [[nodiscard]] double T_stop() const noexcept { return stop_; }
    /// @return Tolerance [run temperature units].
    [[nodiscard]] double window() const noexcept { return window_; }
    /// @return Fraction of the deviation to correct.
    [[nodiscard]] double fraction() const noexcept { return fraction_; }

    [[nodiscard]] std::string name() const override { return "temp_rescale"; }
    /// @brief Consume global kinetic moments immediately after scalar reduction.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -49)};
    }

    /// @brief Publish potential, kinetic and bath energy at setup without changing velocities.
    void initialize_forces(const cpu::LaunchContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    BigInt every_;
    double start_, stop_, window_, fraction_;
    std::optional<std::pair<BigInt, BigInt>> span_;
};

} // namespace ATV::cpu::md
