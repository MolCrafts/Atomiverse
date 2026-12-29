/// @file cuda/dynamics/init.cuh
/// @brief Velocity initialization and momentum control for MD.
/// Accumulator initializers live in cuda/component/zero.cuh and are shared
/// by MD, Evaluate and Minimize, independently of the MD build flag.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/zero.cuh"

namespace ATV::cuda::md
{

/// @brief Removes net linear COM momentum every `freq` steps.
///
/// CUDA sibling of `cpu::md::ZeroLinearMomentum` (`cpu::md::ZeroMomentum`
/// alias). Subtracts `P_cm / M_tot` from every atom's velocity so the net
/// translational drift stays zero — required on stages 2/3/4 of the MSU PE
/// protocol where Langevin + NPT coupling otherwise lets the COM walk away.
///
/// Auto-binds to `end_of_step @ +25` (same slot as the CPU sibling, so
/// it runs after `KineticEnergy(-100)`, `NoseHooverNH(-40)`, the
/// integrator's `end_of_step`, and the recorder/thermo writers at
/// `+20`, but before any user-added end_of_step observer that needs to
/// see drift-corrected velocities).
///
/// Single-GPU scope (no multi-GPU sync). The 4-double D2H of
/// `{Σ mv_x, Σ mv_y, Σ mv_z, Σ m}` at every active step is the
/// dominant cost; for cheap operation use `freq > 1`. The host scalars
/// are computed on the host stream synchronously and the subtract
/// kernel re-launched on the compute stream — this is a deliberate
/// host barrier and is excluded from the Phase H zero-sync recorder
/// contract (integrity components are exempt).
///
/// @see cpu::md::ZeroLinearMomentum for the CPU reference implementation.
class ZeroMomentum : public Component
{
  public:
    /// @brief Construct momentum-removal component.
    /// @param freq Subtract every `freq` `end_of_step` invocations (default 1).
    ///        `freq=0` is treated as 1.
    explicit ZeroMomentum(int freq = 1) : freq_(freq <= 0 ? 1 : freq) {}

    /// @brief Component name.
    /// @return "zero_momentum".
    [[nodiscard]] std::string name() const override { return "zero_momentum"; }

    /// @brief Structural role — none. This is an integrity / drift-
    ///        cancellation hook, not a loop slot
    ///        (Thermostat / Integrator / …).
    /// @return ComponentRole::None.
    /* role default default role 0 */
    /// @brief Write-set: subtracts the drift from every velocity.

    /// @brief Default binding: `end_of_step @ +25` — after thermo/recorder
    ///        writers (`+20`) and the integrator's `end_of_step` slot.
    /// @return Single binding.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +25)};
    }

    /// @brief Allocate the 4 device scratch words `{px, py, pz, M_tot}`
    ///        used to accumulate momentum + total mass each active step.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;

    /// @brief Compute COM momentum on the device, D2H copy, broadcast
    ///        `v_cm = P_cm / M_tot` back as kernel args, subtract from
    ///        every velocity. No-op when `step % freq != 0`.
    /// @param ctx Launch context.
    void launch(const LaunchContext& ctx) override;

    /// @brief Free the device scratch buffer allocated in build().
    /// @param ctx Destroy context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Removal frequency.
    /// @return Integer frequency (always >= 1).
    [[nodiscard]] int frequency_steps() const { return freq_; }

  private:
    int freq_;
    long long step_ = 0;
    // 4 contiguous acc_t = {Σ mv_x, Σ mv_y, Σ mv_z, Σ m}. cudaMalloc'd
    // in build(), zeroed in launch() before each accumulate, cudaFree'd
    // in destroy().
    void* d_scratch_ = nullptr; // acc_t[4]
};

/// @brief Maxwell-Boltzmann velocity initialization.
///
/// Generates Gaussian-distributed velocities at the target temperature
/// and removes center-of-mass velocity (zero total momentum).
///
/// The draw is the CPU one (`ATV::md::velocity_create_draws`: mt19937 by
/// tag, on the host), so a seed gives the same velocities as
/// `cpu::md::InitVelocity` with `dist gaussian`. One-time initialization in
/// build(), once per trajectory: a continued run and an input edit keep the
/// velocities. launch() is a no-op.
///
/// `role()` stays `None` — it is a one-shot setup component, not a loop slot
/// (Integrator / Thermostat / …).
///
/// One-shot setup: seeds Maxwell velocities in `build()`. It is not an
/// energy/force plugin (`provides_energy()` / `provides_force()` stay false).
///
/// @par Units
/// Temperature in Kelvin. Velocities in Angstrom/fs.
/// v_i ~ N(0, sqrt(kB*T / (mvv2e * m_i))) per component.
///
/// @par Usage
/// @code{.cpp}
/// sim.set_observer(md::InitVelocity{300.0, 42});  // 300 K, seed 42
/// @endcode
class InitVelocity : public Component
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Construct velocity initializer.
    /// @param temperature Target temperature [K].
    /// @param seed Random number seed.
    InitVelocity(double temperature, unsigned seed) : temperature_(temperature), seed_(seed) {}

    /// @brief Component name.
    /// @return "init_velocity".
    [[nodiscard]] std::string name() const override { return "init_velocity"; }

    /// @brief Write-set: seeds the Maxwell distribution into v (at build).

    /// @brief Default bindings: initial_integrate at order -2000 (before integrator).
    /// @return Single binding to initial_integrate.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, -2000)};
    }

    /// @brief Refuse atoms without a usable mass before the upload.
    /// @throws std::invalid_argument naming the first offending atom.
    void check_frame(const cpu::Frame& frame, int massless_sites) const override;

    /// @brief Generate Maxwell-Boltzmann velocities on device, remove COM velocity.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;

    /// @brief No-op (velocities initialized once in build).
    /// @param ctx Launch context.
    void launch(const LaunchContext& ctx) override;

    /// @brief Target temperature.
    /// @return Temperature [K].
    [[nodiscard]] double temperature() const { return temperature_; }

    /// @brief Random seed.
    /// @return Seed value.
    [[nodiscard]] unsigned seed() const { return seed_; }

  private:
    double temperature_; ///< Target temperature [K].
    unsigned seed_;      ///< RNG seed.
};

} // namespace ATV::cuda::md
