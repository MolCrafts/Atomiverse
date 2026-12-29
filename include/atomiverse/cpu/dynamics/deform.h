/// @file cpu/dynamics/deform.h
/// @brief CPU affine box-deformation driver (single-axis uniaxial strain).
#pragma once

#include "atomiverse/cpu/component/timestep_protocol.h"
#include <cmath>
#include <optional>
#include <stdexcept>

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Uniaxial affine deformation.
///
/// `Deform` controls the strain of one axis in the two uniaxial-tension modes
/// `erate` and `trate`. At each `initial_integrate` call it sets the
/// chosen box edge to a target length and affinely remaps every owned atom's
/// coordinate along that axis (the default). Multi-rank: every rank applies the
/// same deterministic scaling, so the box stays consistent across ranks without
/// any explicit collective.
///
/// **Reference length `L0`.** `Deform` snapshots `L0` for the
/// deformed axis on the *first* `launch()` (Deform activation) and records that
/// step as the time origin. Strain is therefore referenced to the box at Deform
/// activation, even if earlier MD stages (e.g. an NPT compression) changed the
/// box edge first.
///
/// A positive rate stretches, a negative one compresses. `axis` is 0 = x, 1 =
///y, 2 = z. The remap of positions is always affine; the remap of velocities
///lives in `NvtSllod`. Velocity, final-length and change-of-length modes are
///not supported.
/// `erate` and `trate` coincide only to first order in `R*t`; `trate`
/// holds a constant *relative* rate `L_dot/L = R`.
///
/// Bound at `initial_integrate @ +200`, after VelocityVerlet (+0) and
/// NoseHoover (+100).
class Deform : public cpu::Component, public cpu::TimestepConsumer
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Consume the enclosing integrator's timestep [run time units].
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double timestep) override
    {
        if (!std::isfinite(timestep) || timestep <= 0.0)
            throw std::invalid_argument("Deform: timestep must be finite and positive");
        dt_ = timestep;
    }

    /// @brief Strain mode.
    enum class Mode
    {
        /// Engineering strain: target edge `L = L0*(1 + R*t_elapsed)`,
        /// referenced to the activation-time length `L0`.
        erate,
        /// True (logarithmic) strain: target edge `L = L0*exp(R*t_elapsed)`, a
        /// constant relative rate `L_dot/L = R`.
        trate,
    };

    /// @param mode  Strain mode: `Mode::erate` (engineering) or
    ///        `Mode::trate` (true strain). Named at the call site so
    ///        the two semantics cannot be silently confused.
    /// @param rate  Strain rate `R` along the chosen axis [1 / fs].
    ///        Positive = stretch, negative = compress. `0` disables.
    /// @param dt    MD step size [run time units] -- converts elapsed steps to time.
    /// @param axis  Box axis to deform: 0 = x, 1 = y, 2 = z.
    Deform(Mode mode, double rate, double dt, int axis = 0);

    [[nodiscard]] std::string name() const override { return "deform"; }
    /* role via Integrator base */
    /// @brief Write-set: affine remap of coordinates as the box strains.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 200)};
    }

    /// @brief Reset the `L0` snapshot / activation origin.
    ///
    /// The deformed-axis reference length is re-snapshotted on the next
    /// `launch()`, so a rebuilt driver re-references strain to the box
    /// edge at the new activation point.
    /// @param ctx Build context (unused).
    void build(const BuildContext& ctx) override;

    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Retune the strain rate between `Driver::run()` segments.
    ///
    /// Setting `rate` to 0 disables deformation while keeping the
    /// component registered (no driver rebuild required). The `Mode`
    /// and `L0` snapshot are unchanged.
    /// @param rate New strain rate `R` [1 / run time unit].
    void set_rate(double rate)
    {
        if (!std::isfinite(rate))
            throw std::invalid_argument("Deform: rate must be finite");
        rate_ = rate;
    }

    /// @return Current strain rate `R` [1 / run time unit].
    [[nodiscard]] double rate() const noexcept { return rate_; }

    /// @return Current strain mode.
    [[nodiscard]] Mode mode() const noexcept { return mode_; }

  private:
    Mode mode_;                         ///< erate (engineering) or trate (true strain)
    double rate_;                       ///< strain rate R [1 / run time unit]
    double dt_;                         ///< MD step size [run time units]
    int axis_;                          ///< deformed axis: 0=x, 1=y, 2=z
    double L0_{0.0};                    ///< deformed-axis edge at activation [Angstrom]
    std::optional<double> origin_time_; ///< Time at activation.
};

} // namespace ATV::cpu::md
