/// @file cpu/dynamics/nve_limit.h
/// @brief CPU velocity-Verlet integrator with a per-step displacement
///        (distance) cap.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Velocity Verlet with a per-step displacement (distance) cap.
///
/// Standard velocity-Verlet, but after every `v += dtfm*f` kick a per-atom
/// check caps the per-step displacement so `|v|·dt <= xmax` -- i.e. `xmax` is a
/// **maximum distance moved per step** [run distance units], NOT a velocity. If
/// exceeded, `v` is rescaled (direction-preserving) so the step displacement
/// equals exactly `xmax`. The cap runs in BOTH halves of the integrator (after
/// the initial half-kick AND after the final half-kick), guaranteeing that no
/// atom moves more than `xmax` in any single step.
///
/// The cap uses the Euclidean norm of `v`, not its components, and `xmax` has
///no default.
///
/// Use case: integrate from far-from-equilibrium initial conditions
/// (e.g. compressed amorphous polymer melts) without atoms flying apart
/// from transient force spikes.  Once the system relaxes, the cap is
/// rarely hit and the integrator behaves as plain velocity-Verlet.
///
/// Bound to `initial_integrate @ 0` and `final_integrate @ 0` --
/// replaces (do not combine with) `VelocityVerlet`.
class NVELimit : public cpu::Integrator, public cpu::TimestepProvider {
  public:
    /// @brief Construct a capped integrator with positive finite parameters.
    /// @param dt Timestep [run time units].
    /// @param xmax Maximum distance an atom may move in one step [run distance
    ///             units]. The cap enforces `|v|·dt <= xmax` using the
    ///             Euclidean speed, i.e. `|v| <= xmax/dt`.
    NVELimit(double dt, double xmax);

    std::string name() const override { return "nve_limit"; }
    const cpu::TimestepProvider* as_timestep_provider() const override {
        return this;
    }
    /// @brief Published nuclear timestep [run time units] (the constructor `dt`).
    double timestep() const override { return dt_; }
    /* role via Integrator base */
    /// @brief Write-set: velocity Verlet with a per-step displacement cap.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }
    /// @brief Validate owned masses. Zero-mass sites stay fixed.
    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    double dt_;
    double xmax_;
};

} // namespace md
} // namespace cpu
} // namespace ATV
