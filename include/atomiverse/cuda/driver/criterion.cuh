/// @file cuda/driver/criterion.cuh
/// @brief Built-in termination criteria for CUDA staged workflows.
///
/// Each policy enqueues a verdict on the minimizer stream. The loop
/// composes verdicts after every iteration and publishes the first stop.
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
        : ftol_(ftol), rms_ftol_(rms_ftol), max_dtol_(max_dtol),
          rms_dtol_(rms_dtol), etol_(etol) {}

    /// @brief Identifier reported as the stop reason.
    /// @return `"force_converged"`.
    std::string name() const override { return "force_converged"; }

    /// @brief Choose device judgment for force convergence.
    /// @return True.
    bool judged_on_device() const override { return true; }
    /// @brief Publish Converged when all measured norms satisfy their bounds.
    /// @param ctx Device metrics, verdict slot and execution stream.
    void judge(const JudgeContext& ctx) override;

  private:
    double ftol_, rms_ftol_, max_dtol_, rms_dtol_, etol_;
};

/// @brief Abandon a run whose energy has gone non-finite.
///
/// `Stop`, never `Converged` — which is exactly why the severity order matters. A
/// blown-up system has zero force on every atom (they are all NaN, and NaN fails every
/// `<` comparison), so reporting success for it would be worse than crashing.
///
/// Reads the energy published in the loop’s device metrics.
class StopOnNaN : public Criterion {
  public:
    /// @brief Identifier reported as the stop reason.
    /// @return `"stop_on_nan"`.
    std::string name() const override { return "stop_on_nan"; }

    /// @brief Choose device judgment for the energy guard.
    /// @return True.
    bool judged_on_device() const override { return true; }
    /// @brief Publish Stop when the measured energy is nonfinite.
    /// @param ctx Device metrics, verdict slot and execution stream.
    void judge(const JudgeContext& ctx) override;
};

} // namespace cuda
} // namespace ATV
