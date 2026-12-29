/// @file cuda/dynamics/fix_langevin.cuh
/// @brief CUDA Langevin thermostat.
#pragma once

#include "atomiverse/core/langevin.h"

#include "atomiverse/cuda/component/thermostat.cuh"

#include "atomiverse/cuda/component/timestep_protocol.cuh"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief CUDA sibling of `cpu::md::FixLangevin` — Schneider-Stoll
///        Langevin thermostat applied as an additive `post_force` kick.
///
/// Two forces are added per atom each step:
///
/// 1. Friction (Stokes drag):  `F_drag = -m / (damp · ftm2v) · v`
/// 2. Random kick (FDT-consistent):
///    `F_rand = sqrt(2 m kB T_live / (damp · dt · mvv2e)) / ftm2v · ξ`,
///    `ξ ~ N(0, 1)` per Cartesian component, per atom, per step.
///
/// Live setpoint `T_live = T_start + clamp((step-nfirst)/(nlast-nfirst), 0, 1)
/// · (T_stop - T_start)`. Without `T_stop` it is the constant
/// `T_start`.
///
/// RNG uses NVIDIA cuRAND Philox, with the user seed, global atom tag as
/// subsequence, and eight 32-bit outputs per MD step in its own 2^62-output
/// counter window (separate from initialization and Brownian). State is thread-local;
/// no per-atom state buffer needs migration. Sorting and rank assignment do
/// not change a tagged atom's noise. Individual trajectories differ from
/// CPU RNG streams; ensemble averages retain the same physical contract.
///
/// Bound at `post_force @ +500` — after all physical-force evaluators
/// have accumulated, before any user-defined post-force corrections.
///
/// @see cpu::md::FixLangevin for the CPU reference.
class FixLangevin : public cuda::Thermostat, public cuda::TimestepConsumer
{
  public:
    cuda::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double dt) override
    {
        ATV::md::internal::validate_langevin_timestep(dt);
        if (dt != dt_)
        {
            dt_ = dt;
            ++epoch_;
        }
    }

    /// @brief Construct Langevin thermostat.
    /// @param T_start Ramp start temperature [K].
    /// @param T_stop  Ramp end temperature [K]. `std::nullopt`
    ///                keeps the setpoint at `T_start`.
    /// @param damp    Damping time constant [run time units]. γ = 1/damp.
    /// @param dt      Timestep in run time units if no component publishes one.
    ///                The integrator's published timestep overrides dt for the
    ///                random force (full VelocityVerlet step or outer rRESPA step).
    /// @param seed    RNG seed (reproducible across rank counts).
    FixLangevin(double T_start, std::optional<double> T_stop, double damp, double dt, std::uint32_t seed)
        : ramp_(T_start, T_stop), damp_(damp), dt_(dt), seed_(seed), T_live_(T_start)
    {
        ATV::md::internal::validate_langevin_damping(damp);
        ATV::md::internal::validate_langevin_timestep(dt);
    }

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]` (MD-step
    ///        indices).
    /// @param nfirst First MD step index of the run.
    /// @param nlast  Last MD step index of the run.
    void set_run_span(std::int64_t nfirst, std::int64_t nlast)
    {
        if (nlast < nfirst)
            throw std::invalid_argument("FixLangevin: the run span needs nlast >= nfirst");
        ramp_.set_run_span(nfirst, nlast);
        ++epoch_;
    }

    /// @brief Setup uses the current step. Each Verlet or outer rRESPA
    /// step uses its end temperature, including the final ramp endpoint.
    /// @return Live thermostat setpoint [temperature], updated before each launch.
    [[nodiscard]] double T_target() const noexcept { return T_live_; }

    [[nodiscard]] std::string name() const override { return "fix_langevin"; }
    [[nodiscard]] Role role() const override { return 0; }
    /* role via Thermostat base */
    /// @brief Apply setup and production forces on the outermost level.
    [[nodiscard]] bool supports_respa() const override { return true; }
    /// @brief Writes drag + random forces; the Thermostat kind stays
    ///        energy/force-false so only this concrete overrides.
    [[nodiscard]] bool provides_force() const override { return true; }
    /// @brief Langevin's role is Thermostat, but it functionally writes
    /// drag + random forces into fx/fy/fz — so it advertises
    /// `provides_force()`. This lets a pure Langevin run (no LJ / bonded
    /// evaluator) satisfy `cuda::md::MD::validate_components()`'s "something
    /// writes forces" contract.

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +500)};
    }

    /// @brief The ramp and the noise counter read the device step; the run
    ///        span is a kernel argument (part of the graph epoch).
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return epoch_; }

    void before_launch(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override
    {
        before_launch(ctx);
        launch(ctx);
    }

  private:
    ATV::md::internal::LangevinRamp ramp_;
    double damp_;
    double dt_;
    std::uint32_t seed_;
    double T_live_;
    std::uint64_t epoch_ = 0;
};

} // namespace ATV::cuda::md
