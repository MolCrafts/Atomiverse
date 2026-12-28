/// @file cuda/dynamics/fix_oscillating_efield.cuh
/// @brief Uniform cosine electric field on charged atoms.
#pragma once

#include "atomiverse/core/binding.h"
#include "atomiverse/core/oscillating_efield.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

namespace ATV::cuda::md
{

/// @brief Apply q E0 cos(2π n dt / period + phase) in run units.
///
/// Setup samples the completed step and Verlet samples the step after drift.
/// Energy uses unwrapped coordinates and the field contributes no virial.
/// A published integrator timestep replaces the constructor timestep.
class FixOscillatingEfield : public cuda::Potential, public cuda::TimestepConsumer
{
  public:
    /// @brief Construct a uniform oscillating field.
    /// @param Ex0 x amplitude [run electric field].
    /// @param Ey0 y amplitude [run electric field].
    /// @param Ez0 z amplitude [run electric field].
    /// @param period Positive period [run time].
    /// @param dt Positive timestep [run time].
    /// @param phase Phase offset [rad].
    FixOscillatingEfield(double Ex0, double Ey0, double Ez0, double period, double dt, double phase = 0.)
    {
        ATV::md::internal::validate_oscillating_timestep(dt);
        timestep_ = dt;
        set_field(Ex0, Ey0, Ez0);
        set_waveform(period, phase);
    }

    /// @brief Replace the amplitude.
    /// @param Ex0 Amplitude of \(E_x\) [run electric field].
    /// @param Ey0 Amplitude of \(E_y\) [run electric field].
    /// @param Ez0 Amplitude of \(E_z\) [run electric field].
    void set_field(double Ex0, double Ey0, double Ez0)
    {
        ATV::md::internal::validate_oscillating_amplitude(Ex0, Ey0, Ez0);
        Ex0_ = Ex0;
        Ey0_ = Ey0;
        Ez0_ = Ez0;
    }
    [[nodiscard]] double Ex0() const noexcept { return Ex0_; } ///< Amplitude along x [run electric field].
    [[nodiscard]] double Ey0() const noexcept { return Ey0_; } ///< Amplitude along y [run electric field].
    [[nodiscard]] double Ez0() const noexcept { return Ez0_; } ///< Amplitude along z [run electric field].

    /// @brief Replace the time dependence.
    /// @param period Period \(T\) > 0 [run time].
    /// @param phase Phase \(\varphi\) [rad].
    void set_waveform(double period, double phase)
    {
        ATV::md::internal::validate_oscillating_waveform(period, phase);
        period_ = period;
        phase_ = phase;
    }
    [[nodiscard]] double period() const noexcept { return period_; } ///< Period [run time].
    [[nodiscard]] double phase() const noexcept { return phase_; }   ///< Phase [rad].

    /// @brief Replace the clock. The enclosing integrator publishes its own.
    /// @param timestep \(\Delta t\) > 0 [run time].
    void set_timestep(double timestep) override
    {
        ATV::md::internal::validate_oscillating_timestep(timestep);
        timestep_ = timestep;
    }
    [[nodiscard]] double timestep() const noexcept { return timestep_; } ///< Timestep [run time].

    [[nodiscard]] std::string name() const override { return "fix_oscillating_efield"; }
    cuda::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Identify schedule changes at a run boundary.
    /// @return Hash of the six captured field parameters.
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    void build(const BuildContext& ctx) override { field_units_ = ctx.runtime.units.electric_field; }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;

  private:
    double Ex0_ = 0.0, Ey0_ = 0.0, Ez0_ = 0.0;
    double period_ = 1.0;
    double timestep_ = 1.0;
    double phase_ = 0.0;
    units::Conversion field_units_;
};

} // namespace ATV::cuda::md
