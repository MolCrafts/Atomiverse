/// @file cpu/dynamics/nvt_sllod.h
/// @brief NVT SLLOD integrator with a constant engineering strain rate.
///
/// Replaces `VelocityVerlet`. The thermostat is inside the step, so do not add
/// `NoseHoover` or `Langevin` beside it. This class remaps velocities at the
/// boundary; `Deform` remaps positions.
#pragma once

#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"

namespace ATV::cpu::md
{

/// @brief NVT SLLOD with one strain-rate direction and velocity remap. Supply
/// peculiar velocities on input. After integration the Frame holds laboratory
/// velocities. All directions drift with the half-step laboratory velocity.
///
/// `temperature_K` is the thermostat target, `tau` is the coupling time (100
/// fs in the mechanical protocol), `dt` is the timestep, and `rate`
/// is the engineering rate. `direction` is the Voigt index 0..5
/// (`x y z yz xz xy`). `tchain` is the Nosé–Hoover chain length (default 1).
///
/// One step: `initial_integrate` thermostats with the peculiar KE carried from
/// the previous `final_integrate` (remeasured after a position or
/// velocity edit), kicks and moves; `final_integrate` kicks, measures the peculiar
/// KE and thermostats; `end_of_step` deforms the cell and decides a box flip
/// when a tilt passes half its box length. A decided flip forces the next step
/// to reneighbor; its `pre_exchange` installs the flipped tilts, flips the
/// image flags and remaps. Ordinary rebuilds wrap with a velocity jump at
/// `pre_exchange`. On a pending flip, the drift first accounts for crossings
/// deferred during list reuse in the old basis. Crossings during that drift get
/// only the position remap in the new basis. Between rebuilds coordinates
/// remain continuous for the Verlet displacement check.
///
/// The strain clock is an internal counter, snapshotted from the live cell
/// on the first launch after `build()`. It is not `LaunchContext::step`.
class NvtSllod : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    /// @brief Integrate one engineering strain component with a peculiar-velocity thermostat.
    /// @param temperature_K Target temperature [run temperature units].
    /// @param tau Thermostat damping time [run time units].
    /// @param dt Timestep [run time units].
    /// @param rate Engineering strain rate [1 / run time unit].
    /// @param direction Voigt index 0..5: x y z yz xz xy.
    /// @param tchain Nosé–Hoover chain length (>= 1).
    /// @param psllod Couple the velocity gradient to laboratory velocities for p-SLLOD.
    NvtSllod(double temperature_K, double tau, double dt, double rate, int direction, int tchain = 1,
             bool psllod = false);

    /// @brief Which velocity enters the streaming correction.
    /// @return True for p-SLLOD, false for plain SLLOD.
    [[nodiscard]] bool psllod() const { return psllod_; }

    [[nodiscard]] bool supports_input_changes(InputChange changes) const override
    {
        return !has_input_change(changes, InputChange::Cell | InputChange::Identity);
    }
    void invalidate_inputs(InputChange changes, const cpu::BuildContext& ctx) override;

    [[nodiscard]] std::string name() const override { return "nvt_sllod"; }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] double timestep() const override { return dt_; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {
            ATV::make_binding(ATV::md::Phase::initial_integrate, 0), ATV::make_binding(ATV::md::Phase::pre_exchange, 0),
            ATV::make_binding(ATV::md::Phase::final_integrate, 0), ATV::make_binding(ATV::md::Phase::end_of_step, 0)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Current Nosé–Hoover chain.
    /// @return Chain positions [1] and velocities [1 / run time unit], innermost first.
    [[nodiscard]] ATV::md::SllodChainState thermostat_chain() const { return {eta_, eta_dot_}; }

  private:
    void capture_(const cpu::LaunchContext& ctx);
    void thermostat_(const cpu::LaunchContext& ctx, bool measure);
    [[nodiscard]] double peculiar_ke_(const cpu::LaunchContext& ctx) const;
    void nve_v_(const cpu::LaunchContext& ctx) const;
    void nve_x_(const cpu::LaunchContext& ctx);
    void wrap_(cpu::Frame& frame, bool flip);
    void end_of_step_(const cpu::LaunchContext& ctx);

    double T_;
    double tau_;
    double dt_;
    double rate_;
    int dir_;
    int tchain_;
    bool psllod_;
    int n_dof_ = 0;
    bool armed_ = false;
    bool kicked_ = false;
    BigInt step_ = 0;
    ATV::md::SllodFlow flow_{};
    std::vector<double> eta_;      ///< Chain positions.
    std::vector<double> eta_dot_;  ///< Chain velocities [1 / run time unit].
    std::vector<double> eta_mass_; ///< Chain masses [eV · (run time unit)²].
    /// Peculiar KE [eV] carried between half-steps.
    double ke_current_ = 0;
    bool ke_valid_ = false;
};

} // namespace ATV::cpu::md
