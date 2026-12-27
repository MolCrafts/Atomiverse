/// @file cpu/planewave/internal/convergence.h
/// @brief internal::ConvergenceCheck — unmixed SCF residual convergence test.
///
/// Facade-private residual helper used by `cpu::pw::PW` stages. NOT a
/// `cpu::Component` subclass and never writes `IterationStatus` itself —
/// the Driver Criterion (`PwConverged`) judges the bool this helper sets.
/// `cpu::pw::PW` *is* a `Driver<pw::Phase>` node (restricted fixed-occ path);
/// this type only measures ‖Δρ‖₂.
#pragma once

#include "atomiverse/core/precision.h"
#include <algorithm>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief Final Davidson band-residual norm per unit SCF density tolerance.
///
/// The common upper bound for CPU and CUDA band solves is
/// ‖Hψ − εψ‖₂ < 0.1·tol [Ha], where tol is
/// the SCF tolerance on the unmixed density L2 residual. The factor keeps the
/// band error an order of magnitude under the density error it feeds, the
/// same ratio QE applies between `ethr` and the density error
/// (`PW/src/electrons.f90`, `electrons_scf`: `ethr = MIN(ethr, 0.1*dr2/...)`).
inline constexpr AccReal kBandResidualPerScfTolerance = AccReal(0.1);

/// @brief Final band-residual threshold paired with an SCF tolerance.
/// @param scf_tolerance SCF tolerance on the unmixed density-residual L2 norm
///        (dimensionless).
/// @return Band residual norm threshold [Ha].
inline AccReal band_residual_target(double scf_tolerance) {
    return AccReal(scf_tolerance) * kBandResidualPerScfTolerance;
}

/// @brief Working residual for restricted fixed-occupation Davidson sweeps.
/// @param target Upper bound on the band residual [Ha].
/// @return Working threshold [Ha], never looser than @p target.
///
/// Pulay extrapolates densities formed from independently restarted bands.
/// Leave three guard digits for the resulting orbital error in derivatives.
/// Stop adding guard digits at 1e-13 Ha, near the FP64 residual floor.
inline AccReal fixed_band_solve_target(AccReal target) {
    return std::min(target, std::max(AccReal(1e-13), target * AccReal(1e-3)));
}

/// @brief Density stopping threshold for explicit-grid closed shells.
/// @param tol Requested unmixed density residual norm [Bohr⁻³].
/// @return Working norm [Bohr⁻³], never looser than the request.
///
/// The local force contracts density errors with the ionic potential
/// gradient over the whole cell. Unlike the stationary total energy it
/// is first order in those errors. Retain four guard digits down to the
/// numerical noise of the Fourier density.
inline AccReal fixed_grid_density_target(AccReal tol) {
    return std::min(tol, std::max(AccReal(2e-14), tol * AccReal(1e-4)));
}

/// @brief Ratio of a final band solve's stopping residual to the residual it is
///        certified at (dimensionless).
///
/// Davidson judges residuals of its Ritz vectors before the final
/// Rayleigh–Ritz rotation, and the post-solve check recomputes Hψ − εψ
/// independently. Solving to half the certified threshold leaves that
/// recheck a fixed roundoff margin; without it a solve at
/// band_residual_target(1e-11) = 1e-12 Ha can pass its own test and fail the
/// recheck. Used by the CPU and CUDA final-band solves.
inline constexpr AccReal kFinalSolveMargin = AccReal(0.5);

/// @brief Davidson expansion budget of a final (post-SCF) band solve, CPU and
///        CUDA. A fresh solve from the converged potential needs no more;
///        exhausting it fails the residual certification instead of
///        returning unconverged bands.
inline constexpr int kFinalSolveSweeps = 40;

/// @brief Stopping residual of a final band solve certified at `certified`.
/// @param certified Band residual norm the solve is checked against [Ha].
/// @param restricted_fixed Keep the SCF guard digits for fixed closed shells.
/// @return Working residual [Ha] with at least the final-solve margin.
inline AccReal final_band_solve_target(AccReal certified,
                                       bool restricted_fixed = false) {
    const auto limit = certified * kFinalSolveMargin;
    return restricted_fixed
               ? std::min(limit, fixed_band_solve_target(certified))
               : limit;
}

/// @brief Adaptive Davidson residual schedule for SCF iterations.
///
/// Early SCF iterations do not need converged bands. Following QE's ethr
/// schedule (`PW/src/electrons.f90` `electrons_scf`, `PW/src/c_bands.f90`),
/// the threshold starts loose and tightens with the measured density
/// residual r_i:
///
///     τ_0     = max(τ_final, kInitialHa)
///     τ_{i+1} = max(τ_final, min(τ_i, kTightening · r_i))
///
/// with τ_final = band_residual_target(tol). The SCF may only finish after a
/// band solve at τ_final (`at_target()`), so the converged state is the one
/// a fixed τ_final would give. Used identically by the CPU and CUDA
/// restricted smeared SCF loops.
class BandTolerance {
  public:
    /// @brief Loose starting threshold [Ha]: the ethr QE 7.6 prints on the
    ///        second SCF step of the archived displaced-Si₂ deck (1.03e-3).
    static constexpr AccReal kInitialHa = AccReal(1e-3);
    /// @brief Residual-to-threshold ratio, QE's 0.1 factor in
    ///        `ethr = MIN(ethr, 0.1*dr2/MAX(1,nelec))` (dimensionless).
    static constexpr AccReal kTightening = AccReal(0.1);

    /// @brief Start the schedule for one SCF run.
    /// @param scf_tolerance SCF tolerance on the unmixed density-residual L2
    ///        norm (dimensionless); sets τ_final.
    explicit BandTolerance(double scf_tolerance);

    /// @brief Threshold for the next band solve.
    /// @return Band residual norm threshold [Ha].
    AccReal current() const noexcept { return current_; }
    /// @brief Whether the next band solve uses the final threshold.
    /// @return true once current() equals band_residual_target(tol).
    bool at_target() const noexcept { return current_ == target_; }
    /// @brief Tighten after an SCF iteration (never loosens).
    /// @param density_residual Unmixed density-residual L2 norm of the
    ///        iteration just finished (dimensionless).
    void tighten(AccReal density_residual);

  private:
    AccReal target_;
    AccReal current_;
};

/// @brief Converged when ‖ρ_out(G) − ρ_in(G)‖₂ < tol after warmup.
class ConvergenceCheck {
  public:
    /// @param tol    Convergence tolerance on the unmixed residual L2 norm.
    /// @param warmup Iterations to skip before testing (mixer settling).
    explicit ConvergenceCheck(AccReal tol, int warmup = 2)
        : tol_(tol), warmup_(warmup) {}

    /// @brief Reset the iteration counter (call once per SCF run).
    void reset() { iter_ = 0; }

    /// @brief Test the residual measured before damping or Pulay mixing.
    /// @param resid_l2 ‖ρ_out(G) − ρ_in(G)‖₂.
    /// @return true when past warmup and @p resid_l2 is below tol.
    bool step(AccReal resid_l2);

  private:
    AccReal tol_ = AccReal(1e-8);
    int warmup_ = 2;
    int iter_ = 0;
};

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
