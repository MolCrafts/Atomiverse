/// @file cpu/driver/criteria.h
/// @brief The built-in termination criteria.
///
/// They serve every workflow and compose: `add_criterion(ForceConverged{})` with
/// `add_criterion(StopOnNaN{})`. `Minimize` attaches `ForceConverged` by default in
/// `install_defaults()`, `PathDriver` attaches `AllReplicasConverged` in its constructor. The
/// `Criterion` base is in `cpu/component/criterion.h`; criteria of one domain stay there (SCF's
/// `ScfConverged` is in `cpu/scf/stages/`).
///
/// ## Writing your own
///
/// @code
///   class StopWhenTooHot : public cpu::Criterion {
///     public:
///       explicit StopWhenTooHot(double t_max) : t_max_(t_max) {}
///       std::string name() const override { return "stop_when_too_hot"; }
///       void launch(const cpu::LaunchContext&) override {} // verdict-only
///       Verdict verdict(const cpu::LoopState& s) override {
///           return (temperature(s.frame) > t_max_) ? Verdict::Stop
///                                                  : Verdict::Continue;
///       }
///     private:
///       double t_max_;
///   };
///
///   sim.add_criterion(StopWhenTooHot{2000.0});
/// @endcode
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/stress_target.h"

namespace ATV::cpu
{

/// @brief The five-criteria geometry-optimization convergence test.
///
/// ALL five must hold. It reads `ConvergenceMetrics`, which the Optimizer
/// component publishes — so the tolerances live here, with the *policy*, and
/// not (as they did) as five of the eight positional constructor arguments of
/// `LBFGS`, where changing a tolerance meant touching the algorithm and where
/// `CG` had to duplicate the identical test.
class ForceConverged : public Criterion
{
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    /// @brief Construct the convergence test from its five tolerances.
    /// @param ftol Max force [eV/Å].
    /// @param rms_ftol RMS force [eV/Å].
    /// @param max_dtol Max displacement [Å].
    /// @param rms_dtol RMS displacement [Å].
    /// @param etol Energy change [eV].
    explicit ForceConverged(double ftol = 0.05, double rms_ftol = 0.03, double max_dtol = 0.002,
                            double rms_dtol = 0.001, double etol = 1e-5)
        : ftol_(ftol), rms_ftol_(rms_ftol), max_dtol_(max_dtol), rms_dtol_(rms_dtol), etol_(etol)
    {
    }

    /// @brief Identifier reported as the stop reason.
    /// @return `"force_converged"`.
    [[nodiscard]] std::string name() const override { return "force_converged"; }

    /// @brief Verdict-only: nothing to measure, nothing to launch.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Declare convergence when all five criteria hold.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Converged` if every criterion holds, else `Continue`.
    Verdict verdict(const LoopState& s) override
    {
        const ConvergenceMetrics& m = s.metrics;
        // Judge the METRICS — never the iteration counter. Whether a displacement is
        // meaningful is a fact only the component knows (it has the previous geometry),
        // and it says so in `has_displacement`. A criterion that second-guesses this with
        // `iteration == 0` gets it wrong, and I know because I wrote that first: in the
        // minimizer phase order the optimizer has ALREADY taken a step by the time
        // `convergence_check` runs, so driver-iteration 0 is not the optimizer's first
        // step. Skipping the displacement test there declared an untouched lattice
        // converged, having moved nothing.
        const bool disp_ok = !m.has_displacement || (m.max_displacement < max_dtol_ && m.rms_displacement < rms_dtol_);
        const bool ok = m.max_force < ftol_ && m.rms_force < rms_ftol_ && disp_ok && m.energy_change < etol_;
        return ok ? Verdict::Converged : Verdict::Continue;
    }

  private:
    double ftol_, rms_ftol_, max_dtol_, rms_dtol_, etol_;
};

/// @brief Stop when the isotropic pressure is within a tolerance of a target.
///
/// The *virial* is the configurational stress tensor an evaluator accumulates
/// while it computes forces; the Frame carries it on `kStress` in **Voigt
/// order** — the six independent components of a symmetric 3×3 tensor listed
/// as (xx, yy, zz, xy, xz, yz). That key is **extensive**: it holds a
/// whole-cell energy \(W_{ab}\) in the style's energy unit, not a stress, for
/// every producer (`core/frame_schema.h`). The pressure is therefore its trace
/// over three times the cell volume \(V\), in the run's pressure unit (×
/// nktv2p; real atm, metal bar),
///
/// \[ P = \frac{W_{xx}+W_{yy}+W_{zz}}{3V}\,\texttt{nktv2p}, \]
///
/// and this criterion returns `Converged` once \(|P - P_{\mathrm{target}}|\)
/// drops below `ptol`. Compression is positive. The default `ptol` is 1e-5
/// eV/Å³ (16 bar, 15.8 atm) in the run's style (`units::kStyleDefault`,
/// resolved per run; 1e-5 in lj).
///
/// The kinetic (ideal-gas) term is not included (it has its own key `kStressKinetic`), as fits a 0 K
/// `IsotropicCellRelax` / `JointIsotropicRelax` run.
///
/// `StressConverged` is the per-axis sibling: it reads the same extensive key
/// and compares each selected normal or shear pressure with its own target.
class PressureConverged : public Criterion
{
  public:
    /// @brief Reads the system stress (kStress) every iteration.
    /// @return True.
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    /// @brief Construct the isotropic-pressure test.
    /// @param P_target Target pressure [run's pressure unit]; 0 is a relaxed cell, negative
    ///                 is a tensile setpoint.
    /// @param ptol Absolute pressure tolerance [run's pressure unit]; > 0,
    ///             or `units::kStyleDefault` for 1e-5 eV/Å³ in the run's
    ///             style.
    /// @throws std::invalid_argument for a nonfinite target or a nonpositive
    ///         or nonfinite tolerance.
    explicit PressureConverged(double P_target = 0.0, double ptol = units::kStyleDefault)
        : P_target_(P_target), ptol_(ptol)
    {
        if (!std::isfinite(P_target) || !std::isfinite(ptol) || !(ptol > 0.0 || ptol == units::kStyleDefault))
        {
            throw std::invalid_argument("PressureConverged: finite target and "
                                        "positive finite ptol required");
        }
    }

    /// @brief Identifier reported as the stop reason.
    /// @return `"pressure_converged"`.
    [[nodiscard]] std::string name() const override { return "pressure_converged"; }

    /// @brief Verdict-only: nothing to measure, nothing to launch.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Judge the isotropic virial pressure of the current Frame.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Converged` when |P − P_target| < ptol; `Stop` when the
    ///         volume is nonpositive/nonfinite or pressure is nonfinite;
    ///         otherwise `Continue`.
    Verdict verdict(const LoopState& s) override
    {
        const double V = s.frame.box.volume();
        if (!std::isfinite(V) || !(V > 0.0))
            return Verdict::Stop;
        const auto& st = s.frame.meta.get(kStress);
        // In the run's pressure unit (virial / V · nktv2p).
        const double P = (st[0] / V + st[1] / V + st[2] / V) / 3.0 * s.runtime.units.pressure.scale();
        if (!std::isfinite(P))
            return Verdict::Stop;
        const double ptol = units::resolve_style_default(ptol_, 1e-5 * s.runtime.units.ev_per_cubic_angstrom());
        return (std::fabs(P - P_target_) < ptol) ? Verdict::Converged : Verdict::Continue;
    }

  private:
    double P_target_;
    double ptol_;
};

/// @brief Test the maximum absolute error over selected stress components.
/// With no explicit objective Minimize uses the mounted component targets.
/// The standalone default tests the three normal pressures against zero.
class StressConverged : public Criterion
{
  public:
    /// @brief Reads the system stress (kStress) every iteration.
    /// @return True.
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    /// @brief Follow the cell objective when one is mounted.
    /// @param stol Absolute tolerance [style pressure].
    explicit StressConverged(std::nullopt_t /*follow_optimizer*/ = std::nullopt, double stol = units::kStyleDefault)
        : StressConverged(StressTarget(0.), stol)
    {
        follow_ = true;
    }

    /// @brief Judge a uniform diagonal pressure with independent axis selection.
    /// @param sigma_target Pressure [style pressure].
    /// @param stol Absolute tolerance [style pressure].
    /// @param check_x,check_y,check_z Active normal components.
    explicit StressConverged(double sigma_target, double stol = units::kStyleDefault, bool check_x = true,
                             bool check_y = true, bool check_z = true)
        : StressConverged(StressTarget(sigma_target, {check_x, check_y, check_z}), stol)
    {
    }

    /// @brief Judge a selected stress tensor.
    /// @param target Component pressures and selection.
    /// @param stol Strict tolerance [style pressure], default 1e-4 eV/Å³ in the run style.
    explicit StressConverged(StressTarget target, double stol = units::kStyleDefault) : target_(target), stol_(stol)
    {
        if (!std::isfinite(stol) || !(stol > 0.0 || stol == units::kStyleDefault))
            throw std::invalid_argument("StressConverged: positive finite stol required");
    }

    /// @brief Resolve the objective by value on each driver build.
    /// @param objective Mounted component target or empty for an independent check.
    void resolve_target(const std::optional<StressTarget>& objective)
    {
        if (follow_)
        {
            target_ = objective.value_or(StressTarget(0.));
        }
        else if (objective && target_ != *objective)
        {
            throw std::invalid_argument("StressConverged target or selection conflicts with cell optimizer");
        }
    }

    /// @brief Identifier reported as the stop reason.
    /// @return `"stress_converged"`.
    [[nodiscard]] std::string name() const override { return "stress_converged"; }

    /// @brief Verdict-only: nothing to measure, nothing to launch.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Judge the current geometry, without strain scaling or clipping.
    /// @param s Current iteration state.
    /// @return Stop on invalid data, Converged below tolerance, otherwise Continue.
    Verdict verdict(const LoopState& s) override
    {
        const auto r =
            target_.residual(s.frame.meta.get(kStress), s.frame.box.volume(), s.runtime.units.pressure.scale());
        if (!std::isfinite(r.peak))
            return Verdict::Stop;
        const double stol = units::resolve_style_default(stol_, 1e-4 * s.runtime.units.ev_per_cubic_angstrom());
        return (r.peak < stol) ? Verdict::Converged : Verdict::Continue;
    }

  private:
    StressTarget target_;
    double stol_;
    bool follow_ = false;
};

/// @brief A coupled chain is converged when every replica is.
///
/// Reads `ConvergenceMetrics::replicas_converged`, which the band optimizer publishes
/// as a fraction.
class AllReplicasConverged : public Criterion
{
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    /// @brief Identifier reported as the stop reason.
    /// @return `"all_replicas_converged"`.
    [[nodiscard]] std::string name() const override { return "all_replicas_converged"; }

    /// @brief Verdict-only: nothing to measure, nothing to launch.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Declare convergence when the whole band has converged.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Converged` when `metrics.replicas_converged` reaches 1.0, else
    ///         `Continue`.
    Verdict verdict(const LoopState& s) override
    {
        return (s.metrics.replicas_converged >= 1.0) ? Verdict::Converged : Verdict::Continue;
    }
};

/// @brief Abandon a run whose energy has gone non-finite.
///
/// Stop-only guard: it never contributes a convergence requirement. A blown-up
/// system has zero force on every atom (they are all NaN, and NaN fails every `<`
/// comparison... but a *diverged* one can genuinely park at a force minimum of garbage).
/// Reporting success for it would be worse than crashing.
class StopOnNaN : public Criterion
{
  public:
    /// @brief Identifier reported as the stop reason.
    /// @return `"stop_on_nan"`.
    [[nodiscard]] std::string name() const override { return "stop_on_nan"; }

    /// @brief Verdict-only: nothing to measure, nothing to launch.
    void launch(const LaunchContext& /*ctx*/) override {}

    /// @brief Abandon the run when the measured energy is not finite.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Stop` if `metrics.energy` [eV] is NaN or infinite, else `Continue`.
    Verdict verdict(const LoopState& s) override
    {
        const double e = s.metrics.energy;
        return std::isfinite(e) ? Verdict::Continue : Verdict::Stop;
    }
};

} // namespace ATV::cpu
