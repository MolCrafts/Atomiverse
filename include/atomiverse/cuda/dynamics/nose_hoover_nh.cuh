/// @file cuda/dynamics/nose_hoover_nh.cuh
/// @brief CUDA Nosé–Hoover integrator: NPT, NPH (`tau_T == 0`, thermostat off)
///        or NVT (`tau_P == 0`, barostat off).
///
/// CUDA sibling of `cpu::md::NoseHooverNH`. Same algorithm (Tuckerman
/// 2006 / Shinoda 2004 MTK) and Trotter ordering (P1–P11), same `mtk_term1` /
/// `mtk_term2`. The barostat is a single chain over the active `ε̇_α` set with
/// per-axis `couple_axis[]` guards; non-coupled axes have `ε̇_α ≡ 0`. Pressure
/// is positive ⇔ compressive; per-axis driving pressure
/// `P_α = (σ_αα + 2·KE_α)/V` averaged over coupled axes when `pdim==3` (the
/// legacy isotropic case is bit-identical at equipartition).
///
/// **Replaces (do not add alongside)** `cuda::md::VelocityVerlet` +
/// `cuda::md::NoseHoover` + `cuda::md::Barostat`. Rewrites
/// `frame.scalars->kinetic` and `frame.scalars->conserved` at
/// `end_of_step` so downstream observers (`Thermo`, recorders) see
/// post-NPT values.
///
/// Single-GPU scope (`msu-pe-validation` fixed-scope #1). The pressure sign is
/// the one of `frame.scalars->stress` and Berendsen. Trotter ordering across
/// the three MD phases mirrors `cpu::md::NoseHooverNH::launch`:
///
/// - `initial_integrate` (P1–P6): nhc_baro_half → nhc_atoms_half →
///   update_eps_dot → scale_v_by_baro → kick_v_by_force → propagate_x.
/// - `final_integrate` (P7): kick_v_by_force.
/// - `end_of_step` (P8–P11, after Reduce): recompute KE_global →
///   scale_v_by_baro → update_eps_dot → nhc_atoms_half (reversed
///   atoms-then-baro) → nhc_baro_half → write kinetic + conserved.
///
/// @see cpu::md::NoseHooverNH for the CPU reference + full algorithm
///      documentation block.
#pragma once

#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"

namespace ATV::cuda::md
{

/// @brief CUDA Nosé–Hoover integrator. Same parameters, NPH rule (t0 from
///        `T_target` or the starting temperature, kept across runs) and Trotter
///        ordering as `cpu::md::NoseHooverNH`.
class NoseHooverNH : public cuda::Integrator, public cuda::TimestepProvider
{
  public:
    /// @brief Publishes the step to `cuda::md::MD` (timestep protocol).
    [[nodiscard]] const cuda::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @return The constructor `dt` [fs].
    [[nodiscard]] double timestep() const override { return dt_; }
    /// @brief Construct the integrator for temperature or pressure coupling.
    /// @param T_target Target or barostat reference temperature [run temperature units].
    /// @param tau_T Thermostat damping time [run time units], zero for NPH.
    /// @param P_target Target pressure [run pressure units].
    /// @param tau_P Barostat damping time [run time units], zero for NVT.
    /// @param dt Outermost timestep [run time units].
    /// @param drag Dimensionless chain damping factor.
    /// @param mtchain Number of thermostat chain variables.
    /// @param mpchain Number of barostat chain variables.
    /// @param couple_axis Axes whose lengths respond to pressure.
    /// @param T_stop Final temperature of the ramp [run temperature units].
    ///        Constant setpoint when absent.
    NoseHooverNH(double T_target, double tau_T, double P_target, double tau_P, double dt, double drag = 0.0,
                 int mtchain = 3, int mpchain = 3, std::array<bool, 3> couple_axis = {true, true, true},
                 std::optional<double> T_stop = {});

    /// @brief Set the temperature-ramp run span `[nfirst, nlast]`.
    void set_run_span(std::int64_t nfirst, std::int64_t nlast)
    {
        if (nlast < nfirst)
            throw std::invalid_argument("NoseHooverNH: the run span needs nlast >= nfirst");
        nfirst_ = nfirst;
        nlast_ = nlast;
        ++epoch_;
    }

    /// @return Live thermostat setpoint [K] — for observers.
    [[nodiscard]] double T_target() const noexcept { return T_live_; }
    /// @brief Whether the atom thermostat runs (`tau_T > 0`).
    /// @return True when temperature coupling is enabled.
    [[nodiscard]] bool thermostat() const noexcept { return thermostat_; }
    /// @brief Whether the barostat runs (`tau_P > 0`; 0 is NVT).
    /// @return True when pressure coupling is enabled.
    [[nodiscard]] bool barostat() const noexcept { return barostat_; }
    /// @brief Reference temperature [K]: the live setpoint with a
    ///        thermostat, else the barostat t0 (0 before the first build).
    /// @return Thermostat target or barostat reference temperature [run temperature units].
    [[nodiscard]] double reference_temperature() const noexcept { return thermostat_ ? T_live_ : t0_; }

    [[nodiscard]] bool changes_box(int stage) const override
    {
        return barostat_ && stage == slot_of(ATV::md::Phase::initial_integrate);
    }
    [[nodiscard]] std::string name() const override { return "nose_hoover_nh"; }
    /// @brief rRESPA hooks (chains and barostat outermost, kicks on every
    ///        level, remap and drift innermost).
    [[nodiscard]] bool supports_respa() const override { return true; }
    /// @brief Pair/bonded virial must be on for the barostat — otherwise
    ///        P = 2KE/V only and the cell explodes (GH200 1335298, +28% in 80
    ///        steps). NVT does not read it.
    [[nodiscard]] bool requires_system_stress() const override { return barostat_; }
    /* role via Integrator base */
    /// @brief Write-set: MTK: propagates x and v, and scales the cell.
    /// @brief Reads — consumes `Stress` to drive ε̇ via `update_eps_dot_`.

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0),
                ATV::make_binding(ATV::md::Phase::end_of_step, -40)};
    }

    ~NoseHooverNH() override;
    NoseHooverNH(const NoseHooverNH&) = delete;
    NoseHooverNH& operator=(const NoseHooverNH&) = delete;
    NoseHooverNH(NoseHooverNH&&) noexcept;
    NoseHooverNH& operator=(NoseHooverNH&&) noexcept;
    /// @brief Every kernel reads the device step; the run span is a kernel
    ///        argument (part of the graph epoch).
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override { return epoch_; }
    void initialize_forces(const LaunchContext& ctx) override;
    /// @brief Refuse atoms without a usable mass before the upload.
    /// @throws std::invalid_argument naming the first offending atom.
    void check_frame(const cpu::Frame& frame, int massless_sites) const override;

    void build(const BuildContext& ctx) override;
    /// @brief Host mirror of the ramped target (`T_target()`).
    void before_launch(const LaunchContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    // Configuration
    double T_target_, T_stop_;
    double tau_T_, P_target_, tau_P_, dt_, drag_;
    /// @brief Whether the thermostat runs: false for `tau_T == 0` (NPH).
    bool thermostat_;
    /// @brief Whether the barostat runs: false for `tau_P == 0` (NVT).
    bool barostat_;
    /// @brief Reference temperature [K] without a thermostat; 0 until the first
    /// build.
    double t0_ = 0;
    int mtchain_, mpchain_, pdim_ = 3;
    std::array<bool, 3> couple_axis_;
    std::int64_t nfirst_ = 0, nlast_ = 0;

    double T_live_ = 0;
    std::uint64_t epoch_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
