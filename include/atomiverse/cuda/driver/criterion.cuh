/// @file cuda/driver/criterion.cuh
/// @brief Built-in termination criteria for CUDA staged workflows.
///
/// Criteria are Components (cuda/component/criterion.cuh). The driver builds
/// and destroys each instance through its Plan, executes any measurement
/// bindings, then polls verdict(). All declared convergence requirements must
/// succeed; stop-only guards are neutral unless they request Stop.
///
/// Both host polling and device submission use the same comparisons.
#pragma once

#include "atomiverse/core/precision.h"
#include <cmath>
#include <memory>
#include <string>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV {
namespace cuda {

// ─── Built-in handlers ──────────────────────────────────────────────────────
//
// Each of these used to BE a driver category. They are now ~10 lines apiece, and they
// compose: a Minimize run that must also give up on a blown-up geometry is
// `ForceConverged{} + StopOnNaN{}`, which needed a new class before.

namespace driver::internal {
struct ForceThresholds {
    double force, rms_force, displacement, rms_displacement, energy;
    __host__ __device__ Verdict operator()(const ConvergenceMetrics& m) const {
        const bool disp_ok = !m.has_displacement
                             || (m.max_displacement < displacement
                                 && m.rms_displacement < rms_displacement);
        return m.max_force < force && m.rms_force < rms_force && disp_ok
                       && m.energy_change < energy
                   ? Verdict::Converged
                   : Verdict::Continue;
    }
};
} // namespace driver::internal

/// @brief The five-criteria geometry-optimization convergence test.
///
/// ALL five must hold. It reads `ConvergenceMetrics`, which the Optimizer component publishes
/// (`cuda::minimizer::ConvCheck` does the reduction) — so the tolerances live here, with
/// the *policy*, and not (as they did) as five of the eight positional constructor
/// arguments of `cuda::minimizer::LBFGS`, where changing a tolerance meant touching the
/// algorithm and where `CG` had to carry the identical five-way test.
///
/// Identical rule, identical defaults, identical units as `cpu::ForceConverged` — the
/// two backends must converge on the same criteria or a CPU/GPU parity test means
/// nothing.
class ForceConverged : public Criterion {
  public:
    bool contributes_to_convergence() const override { return true; }
    /// @brief Construct the convergence test from its five tolerances.
    /// @param ftol Max force [eV/Å].
    /// @param rms_ftol RMS force [eV/Å].
    /// @param max_dtol Max displacement [Å].
    /// @param rms_dtol RMS displacement [Å].
    /// @param etol Energy change [eV].
    explicit ForceConverged(double ftol = 0.05, double rms_ftol = 0.03,
                            double max_dtol = 0.002, double rms_dtol = 0.001,
                            double etol = 1e-5)
        : thresholds_{ftol, rms_ftol, max_dtol, rms_dtol, etol} {}

    /// @brief Identifier reported as the stop reason.
    /// @return `"force_converged"`.
    std::string name() const override { return "force_converged"; }

    /// @brief Declare convergence when all five criteria hold.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Converged` if every criterion holds, else `Continue`.
    Verdict verdict(const LoopState& s) override {
        return thresholds_(s.metrics);
    }

    /// @brief Bind the five tolerances to the CUDA convergence kernel.
    /// @return The stream-ordered policy for this criterion.
    DevicePolicy device_policy() const override;

  private:
    driver::internal::ForceThresholds thresholds_;
};

/// @brief Abandon a run whose energy has gone non-finite.
///
/// `Stop`, never `Converged` — which is exactly why the severity order matters. A
/// blown-up system has zero force on every atom (they are all NaN, and NaN fails every
/// `<` comparison), so reporting success for it would be worse than crashing.
///
/// Reads only `ConvergenceMetrics::energy`, i.e. what a component already brought back to the
/// host. It does not — and on this backend must not — read the device frame.
class StopOnNaN : public Criterion {
  public:
    /// @brief Identifier reported as the stop reason.
    /// @return `"stop_on_nan"`.
    std::string name() const override { return "stop_on_nan"; }

    /// @brief Bind the nonfinite energy guard.
    /// @return The stream-ordered policy for this criterion.
    DevicePolicy device_policy() const override;

    /// @brief Abandon the run when the measured energy is not finite.
    /// @param s Iteration index, frame, context, metrics.
    /// @return `Stop` if `metrics.energy` [eV] is NaN or infinite, else `Continue`.
    Verdict verdict(const LoopState& s) override {
        const double e = s.metrics.energy;
        return std::isfinite(e) ? Verdict::Continue : Verdict::Stop;
    }
};

} // namespace cuda
} // namespace ATV
