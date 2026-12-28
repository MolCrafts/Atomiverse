/// @file cpu/planewave/stages/pw_converged.h
/// @brief PwConverged — Criterion at `pw::Phase::check` for plane-wave SCF.
#pragma once

#include <limits>
#include <string>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"

namespace ATV {
namespace cpu {
namespace pw {

/// @brief How one SCF sweep solved its bands and potential.
///
/// The diagonalization stage publishes it. Together with the density residual
/// of the loop's `ConvergenceMetrics` it is everything `PwConverged` reads.
struct PwSweep {
    /// Davidson residual norm this sweep was solved to [Ha].
    AccReal band_tolerance = std::numeric_limits<AccReal>::infinity();
    /// The sweep used a shortcut: bands from the previous subspace alone,
    /// which can miss a crossing, or an extrapolated XC potential. Its density
    /// only feeds the next sweep.
    bool predictor = true;
};

/// @brief Plane-wave convergence Criterion.
///
/// Converged when the published density residual ‖ρ_out − ρ_in‖₂ is below its
/// tolerance after the warm-up sweeps, and the sweep that gave it solved the
/// full problem (no predictor) with bands at their final residual target. A
/// small residual between two loosely solved sweeps is not a solution.
class PwConverged : public cpu::Criterion {
  public:
    /// @brief This criterion must be satisfied for the loop to converge.
    /// @return True.
    bool contributes_to_convergence() const override { return true; }

    /// @param sweep Published description of the latest sweep; outlives this.
    /// @param density_tolerance Limit of the density residual norm [Bohr⁻³].
    /// @param band_tolerance Final Davidson residual target [Ha]. Inclusive.
    PwConverged(const PwSweep& sweep, AccReal density_tolerance,
                AccReal band_tolerance)
        : sweep_(sweep), density_(density_tolerance),
          band_tolerance_(band_tolerance) {}

    /// @brief Component identifier / stop reason.
    /// @return `"pw_converged"`.
    std::string name() const override { return "pw_converged"; }

    /// @brief Bind to `pw::Phase::check` (measurement is a no-op).
    /// @return Single binding.
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::pw::Phase::check, 0)};
    }

    /// @brief No-op measure. The earlier stages published the metrics.
    void launch(const LaunchContext&) override {}

    /// @brief Judge the sweep just completed. Called once per iteration.
    /// @param state Loop state; reads `metrics.residual`.
    /// @return `Converged` when every requirement is met, else `Continue`.
    ATV::Verdict verdict(const cpu::LoopState& state) override {
        // Count the sweep for the warm-up even when it is a predictor.
        const bool density = density_.step(AccReal(state.metrics.residual));
        const bool solved =
            !sweep_.predictor && sweep_.band_tolerance <= band_tolerance_;
        return density && solved ? ATV::Verdict::Converged
                                 : ATV::Verdict::Continue;
    }

  private:
    const PwSweep& sweep_;
    internal::ConvergenceCheck density_;
    AccReal band_tolerance_;
};

} // namespace pw
} // namespace cpu
} // namespace ATV
