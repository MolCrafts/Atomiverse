/// @file cuda/dynamics/velocity_verlet.cuh
/// @brief VelocityVerlet -- velocity-Verlet time integrator component.
///
/// Implements the velocity-Verlet algorithm for Newtonian dynamics:
///
/// Initial integrate (first half-step):
/// @f[ v(t + \tfrac{1}{2}\Delta t) = v(t) + \tfrac{1}{2}\Delta t \cdot a(t) @f]
/// @f[ x(t + \Delta t) = x(t) + \Delta t \cdot v(t + \tfrac{1}{2}\Delta t) @f]
///
/// Final integrate (second half-step):
/// @f[ v(t + \Delta t) = v(t + \tfrac{1}{2}\Delta t) + \tfrac{1}{2}\Delta t \cdot a(t + \Delta t) @f]
///
/// Auto-binds to initial_integrate and final_integrate phases.
/// CUDA-free header.
///
/// Reference: Verlet (1967). Computer "Experiments" on Classical Fluids.
/// Physical Review, 159(1), 98-103.
///
/// @see md::Phase::initial_integrate, md::Phase::final_integrate
#pragma once

#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

#include <bit>
#include <cstdint>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV {
namespace cuda {
namespace md {

/// @brief Velocity-Verlet integrator. Auto-binds to initial_integrate and final_integrate.
///
/// Dispatches to the appropriate kernel based on `ctx.stage`:
/// - `Phase::initial_integrate`: updates velocities (half-step) and positions.
/// - `Phase::final_integrate`: updates velocities (half-step).
class VelocityVerlet : public cuda::Integrator, public cuda::TimestepProvider {
  public:
    /// @brief Publishes the step to `cuda::md::MD` (timestep protocol).
    const cuda::TimestepProvider* as_timestep_provider() const override {
        return this;
    }
    /// @return The constructor `dt` [fs].
    double timestep() const override { return dt_; }
    bool supports_input_changes(InputChange) const override { return true; }
    /// @brief Construct with a time step.
    /// @param dt Time step [fs].
    explicit VelocityVerlet(double dt) : dt_(dt) {}

    /// @brief Component name.
    /// @return "velocity_verlet".
    std::string name() const override { return "velocity_verlet"; }
    /// @brief LAMMPS `fix nve` rRESPA hooks: every level kicks with its own
    ///        step, the innermost level also drifts.
    bool supports_respa() const override { return true; }
    bool graph_capturable() const override { return true; }
    /// @brief Identify the timestep captured in both Verlet kicks and drift.
    /// @return Exact bit pattern of the timestep in run time units.
    std::uint64_t graph_epoch() const override {
        return std::bit_cast<std::uint64_t>(dt_);
    }
    Role role() const override { return 0; }

    /// @brief Structural role — the time-step integrator.
    ///
    /// Mirrors `cpu::md::VelocityVerlet`. `cuda::md::MD::validate_components()`
    /// requires ≥ 1 `Integrator`-role component at build time.
    /// @return ComponentRole::Integrator.
    /* role via Integrator base */
    /// @brief Write-set: half-kick (v) + drift (x).

    /// @brief Default bindings: initial_integrate (order 0) and final_integrate (order 0).
    /// @return Two DefaultBinding entries.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }

    /// @brief Per-step kernel launch (dispatches by phase).
    /// @param ctx Launch context with phase and step information.
    void launch(const LaunchContext& ctx) override;

  private:
    double dt_; ///< Time step [fs].
};

} // namespace md
} // namespace cuda
} // namespace ATV
