/// @file cpu/dynamics/init.h
/// @brief CPU MD infrastructure components: KineticEnergy, InitVelocity,
///        ZeroMomentum.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/velocity_create.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/zero.h"

namespace ATV::cpu::md
{

/// @brief Kinetic energy and kinetic stress at the end_of_step phase.
///
/// From the owned velocities of the state the step leaves:
/// `kStressKinetic` = mvv2e·Σ m v_α v_β (Voigt xx yy zz xy xz yz,
/// extensive like `kStress`: not divided by V) and `kKinetic` = half its trace,
/// the kinetic energy and the kinetic part of the pressure. One reduction,
/// OpenMP over rows.
class KineticEnergy : public cpu::Observer
{
  public:
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    [[nodiscard]] std::string name() const override { return "kinetic_energy"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, -100)};
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;
};

/// @brief Remove net linear COM momentum every `freq` steps.
///
/// Prevents flying-ice-cube drift that accumulates under Langevin + NPT
/// coupling (the stochastic Langevin kicks plus barostat scaling slowly bias
/// the COM away from 0, and the barostat alone doesn't zero it). Bound late in
/// `end_of_step` so the freshly-integrated velocities are zeroed before the
/// next step.
class ZeroMomentum : public cpu::Component
{
  public:
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @param freq Remove momentum every `freq` steps (default 1).
    explicit ZeroMomentum(int freq = 1) : freq_(freq)
    {
        if (freq <= 0)
            throw std::invalid_argument("Momentum removal interval must be positive");
    }

    [[nodiscard]] std::string name() const override { return "zero_linear_momentum"; }
    /// @brief Write-set: subtracts the drift from every velocity.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // +25 = after KineticEnergy (@-100) / Reduce (@-50) /
        // NoseHooverNH (@-40) so we only touch post-integration
        // velocities.  ThermoPrinter sits at +20, also behind us.
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +25)};
    }
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    int freq_;
};

/// @brief Maxwell-Boltzmann velocity initialization (build-time only).
///
/// The draw defaults to a Gaussian, the Maxwell-Boltzmann distribution of one
///velocity component; a uniform draw is available. The angular momentum is left
///alone.
///
/// Generates velocities from the chosen `dist` scaled by `1/sqrt(m)`,
/// removes the COM velocity, then rescales to the exact target
/// temperature. The draw is `ATV::md::velocity_create_draws` (by tag),
/// the one `cuda::md::InitVelocity` makes, so a seed gives the same
/// velocities on both devices. It happens at build, once per trajectory:
/// a continued run and an input edit keep the velocities. No-op during
/// launch().
class InitVelocity : public cpu::Component
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @param temperature Target temperature [K].
    /// @param seed Random number generator seed.
    /// @param dist Velocity-draw distribution (default `gaussian`).
    InitVelocity(double temperature, unsigned seed, ATV::md::VelocityDist dist = ATV::md::VelocityDist::gaussian);

    [[nodiscard]] std::string name() const override { return "init_velocity"; }
    /// @brief Write-set: seeds the Maxwell distribution into v (at build).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, -999)};
    }
    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    /// @brief Velocity-draw distribution.
    [[nodiscard]] ATV::md::VelocityDist dist() const { return dist_; }

  private:
    double temperature_;
    unsigned seed_;
    ATV::md::VelocityDist dist_;
};

} // namespace ATV::cpu::md
