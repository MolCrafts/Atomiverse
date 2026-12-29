/// @file core/verdict.h
/// @brief Verdict and ConvergenceMetrics: what a loop's termination is decided from.
///        Backend-agnostic, CUDA-free.
#pragma once

namespace ATV
{

/// @brief What a criterion says after an iteration.
///
/// Stop represents failure and must take precedence over successful convergence.
/// Composition belongs to the backend's criterion contract: CPU requires all
/// declared convergence requirements on all ranks, while stop-only guards are
/// neutral.
enum class Verdict
{
    Continue = 0,  ///< Keep looping.
    Converged = 1, ///< Terminate — successfully. The answer is the current state.
    Stop = 2       ///< Terminate — without success (budget, NaN, wall clock, interrupt).
};

/// @brief What becomes of the iteration just executed. **Not a termination.**
///
/// Not a `Verdict`: a rejected Monte Carlo trial discards one iteration's work and the run goes on.
///
/// So there are two orthogonal policy slots on a loop, and every loop has both:
///
///   - `Criterion`     — *should the loop stop?*        (after the outcome is applied)
///   - `OutcomePolicy` — *does this iteration count?*   (before the loop asks that)
///
/// Metropolis is one implementation of the second. Nothing about it is Monte-Carlo-
/// specific from the loop's point of view — a rejected iteration is a rejected
/// iteration.
enum class Outcome
{
    Commit,  ///< Keep the iteration's work. The default when no policy is attached.
    Rollback ///< Discard it and restore the pre-iteration state.
};

/// @brief What the loop's components measured this iteration, for criteria to judge.
///
/// The convergence quantities (forces, displacements, ΔE, band fraction) that a termination
/// `Criterion` reads: an optimizer measures, a criterion decides.
///
/// Fields not written this iteration keep their previous value; `has_displacement` is false on
/// iteration 0, when there is no previous geometry.
struct ConvergenceMetrics
{
    double energy = 0.0;           ///< Total energy [eV].
    double max_force = 0.0;        ///< Max atomic force magnitude [eV/Å].
    double rms_force = 0.0;        ///< RMS force [eV/Å].
    double max_displacement = 0.0; ///< Max displacement since last iteration [Å].
    double rms_displacement = 0.0; ///< RMS displacement [Å].
    double energy_change = 0.0;    ///< |ΔE| since last iteration [eV].
    bool has_displacement = false; ///< False on iteration 0 / after a migration reset.

    /// @brief Fraction of coupled replicas that have met their criterion, in [0,1].
    ///
    /// A band is converged only when this is 1. Every loop without replicas leaves it at 0.
    double replicas_converged = 0.0;

    /// @brief Dimensionless residual of this iteration (0 when the loop has none).
    ///
    /// Amplitude change max|Δt| for coupled cluster; max |g| of the CASSCF
    /// orbital gradient. Other loops leave it 0 and judge `energy_change` /
    /// forces instead. The stage publishes it; a Criterion decides. Units
    /// are not eV.
    double residual = 0.0;
};

} // namespace ATV
