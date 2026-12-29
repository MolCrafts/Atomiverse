/// @file cuda/dynamics/nvt_sllod.cuh
/// @brief CUDA NVT SLLOD. Same step as `cpu::md::NvtSllod`.
///
/// Replaces `VelocityVerlet` and thermostats peculiar velocities itself.
/// The flow (cell, strain clock, flip decision) and the Nosé–Hoover chain
/// live in device memory: end_of_step deforms the cell and decides a box flip
/// on the device; the next pre_exchange executes it on the device, and the cell
/// motion makes the neighbor gate rebuild. The host never reads the cell back
/// during a run. `changes_box` is true at `end_of_step` and, when a flip is
/// possible, at `pre_exchange`. CUDA-free header.
#pragma once

#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief NVT SLLOD with one strain-rate direction and velocity remap. Supply
/// peculiar velocities on input. After integration the Frame holds laboratory
/// velocities. Shear couples through the original peculiar velocity. Extension
/// uses the reversible split drift.
///
/// Parameters as `cpu::md::NvtSllod`: temperature [K], `Tdamp` [run time units],
/// timestep [run time units], engineering rate [1 / run time unit], Voigt direction 0..5
/// (`x y z yz xz xy`) and the Nosé–Hoover chain length `tchain` (default 1).
class NvtSllod : public cuda::Integrator, public cuda::TimestepProvider
{
  public:
    /// @brief Publishes the step to `cuda::md::MD` (timestep protocol).
    [[nodiscard]] const cuda::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @return The constructor `dt` [run time units].
    [[nodiscard]] double timestep() const override { return dt_; }
    /// @param temperature_K Target temperature [K].
    /// @param tau Thermostat damping time [run time units].
    /// @param dt Timestep [run time units].
    /// @param rate Engineering strain rate [1 / run time unit].
    /// @param direction Voigt index 0..5: x y z yz xz xy.
    /// @param tchain Nosé–Hoover chain length (>= 1).
    NvtSllod(double temperature_K, double tau, double dt, double rate, int direction, int tchain = 1);
    ~NvtSllod() override;
    NvtSllod(const NvtSllod&) = delete;
    NvtSllod& operator=(const NvtSllod&) = delete;
    NvtSllod(NvtSllod&&) noexcept;
    NvtSllod& operator=(NvtSllod&&) noexcept;

    [[nodiscard]] bool changes_box(int stage) const override
    {
        return stage == slot_of(ATV::md::Phase::end_of_step) ||
               (can_flip_ && stage == slot_of(ATV::md::Phase::pre_exchange));
    }
    /// @brief A shear direction (yz, xz, xy) writes a tilt factor, so the
    ///        plan must dispatch general-cell kernels from the first step.
    [[nodiscard]] bool tilts_box() const override { return dir_ >= 3; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] std::string name() const override { return "nvt_sllod"; }
    [[nodiscard]] Role role() const override { return 0; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {
            ATV::make_binding(ATV::md::Phase::initial_integrate, 0), ATV::make_binding(ATV::md::Phase::pre_exchange, 0),
            ATV::make_binding(ATV::md::Phase::final_integrate, 0), ATV::make_binding(ATV::md::Phase::end_of_step, 0)};
    }

    /// @brief Kernels read the device step; the first-step kick and
    ///        measurement are host state folded into the graph epoch.
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return (kicked_ ? 1u : 0u) | (measured_ ? 2u : 0u); }

    /// @brief Refuse atoms without a usable mass before the upload.
    /// @throws std::invalid_argument naming the first offending atom.
    void check_frame(const cpu::Frame& frame, int massless_sites) const override;

    void build(const BuildContext& ctx) override;
    /// @brief Host strain clock and edge-positivity check (no device work).
    void before_launch(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    /// @brief Current Nosé–Hoover chain.
    ///
    /// Diagnostic: synchronizes the device and copies the chain back, so it
    /// is for after a run (or tests), never inside a step.
    /// @return Chain positions [1] and velocities [1 / run time unit], innermost first.
    [[nodiscard]] ATV::md::SllodChainState thermostat_chain() const;

  private:
    double T_, tau_, dt_, rate_;
    int dir_;
    int tchain_;
    bool armed_ = false;
    bool kicked_ = false;
    bool measured_ = false;
    bool can_flip_ = false;
    long long step_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
