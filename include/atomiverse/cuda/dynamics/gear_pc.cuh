/// @file cuda/dynamics/gear_pc.cuh
/// @brief Fifth-order Gear predictor–corrector with the Gaussian and
///        configurational thermostats — the CUDA twin of
///        `cpu/dynamics/gear_pc.h` (Petravic & Delhommelle, J. Chem. Phys.
///        118, 7477 (2003); configurational thermostat of Braga & Travis,
///        J. Chem. Phys. 123, 134101 (2005)).
///
/// The equations of motion are integrated as the first-order system
/// \f[
///   \dot r_i = v_i + \xi F^U_i,
///   \qquad \dot v_i = \frac{F_i}{m_i} - \alpha\,w_i, \qquad
///   \dot\xi = \frac{1}{Q}\Bigl(\sum_i |F^U_i|^2
///               - k_B T_0 \sum_i \nabla_i^2 U\Bigr)
/// \f]
/// (\(F^U\) the interaction force, external drives removed)
/// with the six-value Nordsieck history of `core/gear_pc.h` per variable,
/// kept on the device. \(\alpha\) is the Gauss multiplier that holds
/// \(\sum_i m_i w_i^2\) of the peculiar velocities \(w\) fixed (kinetic,
/// flow-free or transverse definition, `cpu::md::GaussKind`); the corrector
/// is followed by a projection onto the constraint. The thermostat
/// parameters are the CPU backend's (`cpu/dynamics/gauss_thermostat.h`).
///
/// Every step launch only enqueues kernels: the multiplier, the projection
/// scale and \(\xi\) are device scalars (iron law 10). The Nordsieck start
/// runs at the backend's initial force evaluation, so a run on unchanged
/// inputs continues the history and \(\xi\) of the previous run on both
/// backends. An input edit restarts them. Diagnostics are read back when
/// the run returns.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/gauss_thermostat.h"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/timestep_protocol.cuh"
#include "atomiverse/cuda/dynamics/configurational_temperature.cuh"

namespace ATV::cuda::md
{

/// @brief Gear predictor–corrector integrator, optionally thermostatted.
class GearPC : public cuda::Integrator, public cuda::TimestepProvider, public cuda::CurvatureConsumer
{
  public:
    /// @brief Unthermostatted (NVE) integration.
    /// @param dt Time step [time unit of the run's unit system] (> 0).
    explicit GearPC(double dt);
    /// @brief Gaussian isokinetic integration.
    /// @param dt Time step (> 0).
    /// @param thermostat Constrained temperature definition and target.
    GearPC(double dt, cpu::md::GaussThermostat thermostat);
    /// @brief Configurational (Braga–Travis) thermostat.
    /// @param dt Time step (> 0).
    /// @param thermostat Target temperature and thermostat mass.
    GearPC(double dt, cpu::md::ConfigurationalThermostat thermostat);
    ~GearPC() override;
    GearPC(const GearPC&) = delete;
    GearPC& operator=(const GearPC&) = delete;
    GearPC(GearPC&&) noexcept;
    GearPC& operator=(GearPC&&) noexcept;

    [[nodiscard]] std::string name() const override { return "gear_pc"; }
    [[nodiscard]] const cuda::TimestepProvider* as_timestep_provider() const override { return this; }
    [[nodiscard]] double timestep() const override { return dt_; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::uint64_t graph_epoch() const override;
    CurvatureConsumer* as_curvature_consumer() override { return configurational_ ? this : nullptr; }
    void set_curvature_terms(std::vector<CurvatureSource*> sources, std::vector<const ExternalDrive*> drives) override;

    /// Predictor, the Nordsieck start (after every force term of the
    /// initial evaluation), corrector.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::post_force, 1000),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0)};
    }

    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    /// @brief Refuse atoms without a usable mass before the upload.
    /// @throws std::invalid_argument naming the first offending atom.
    void check_frame(const cpu::Frame& frame, int massless_sites) const override;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    /// @brief Start the Nordsieck history from the frame's state and the
    ///        initial forces (first run, or after an input edit).
    /// @throws std::runtime_error when the constrained kinetic energy is
    ///         zero for a Gaussian thermostat.
    void initialize_forces(const LaunchContext& ctx) override;
    /// @brief Read the diagnostics back; reports a thermostat fault.
    void on_retrieve(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    /// @brief \(|\sum m w^2 / K_0 - 1|\) the last corrector left before the
    ///        projection (0 without a Gaussian thermostat), as of the last
    ///        returned run.
    [[nodiscard]] double constraint_drift() const { return drift_; }
    /// @brief Gauss multiplier \(\alpha\) of the last step [1/time].
    [[nodiscard]] double gauss_multiplier() const { return alpha_; }
    /// @brief Configurational thermostat variable \(\xi\)
    ///        [length²/(energy·time)].
    [[nodiscard]] double xi() const { return xi_; }
    /// @brief \(T_{C1}\) of the last corrector evaluation [K].
    [[nodiscard]] double configurational_temperature() const { return t_c1_; }

  private:
    void start_(const LaunchContext& ctx);
    void measure_(const LaunchContext& ctx, bool with_force, bool projection);
    void project_(const LaunchContext& ctx);
    void throw_on_fault_(int status) const;

    double dt_;
    std::optional<cpu::md::GaussThermostat> gauss_;
    std::optional<cpu::md::ConfigurationalThermostat> configurational_;
    CurvatureAssembly assembly_;
    bool started_ = false;

    double drift_ = 0.0;
    double alpha_ = 0.0;
    double xi_ = 0.0;
    double t_c1_ = 0.0;

    /// Device history, thermostat scalars and the species table.
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda::md
