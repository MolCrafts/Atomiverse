/// @file cuda/minimize/cg.cuh
/// @brief cuda::minimizer::CG — Polak-Ribière+ or Fletcher–Reeves conjugate-gradient
///        Optimizer component.
///
/// CUDA mirror of `cpu::minimizer::CG`: a hot-swappable alternative to
/// `cuda::minimizer::LBFGS` / `SteepestDescent` inside
/// `cuda::minimizer::Minimize`. Same outer contract as the CPU class —
/// binds `search_direction`, `line_search` (picks the step and moves) and
/// `convergence_check` (PUBLISHES its metrics into `ctx.runtime.loop.metrics`;
/// a `cuda::Criterion` judges them — the component decides nothing).
///
/// Default algorithm (Polak-Ribière+):
///   d_0 = -g_0
///   For k ≥ 1:
///     β = max(0, (g_k · (g_k − g_{k−1})) / (g_{k−1} · g_{k−1}))
///     d_k = -g_k + β · d_{k−1}
///   x_{k+1} = x_k + α · d_k with α from the line search
///
/// Fletcher–Reeves uses β = ‖g_k‖² / ‖g_{k−1}‖². Both restart with
/// β = 0 for zero denominator or a non-descent direction.
///
/// Execution model: the iteration is **GPU-pure compute** — β is produced and consumed entirely on the
/// device (a fused dot-product reduction feeds a single-thread β kernel
/// whose result the step kernel reads by pointer, the same
/// device-scalar chaining as `cuda::md::NoseHoover`'s scale factor), and the
/// line search is a loop the device controls (`internal/line_search.cuh`).
/// The shared `ConvCheck` publishes metrics for device or host policies.
///
/// **Tolerances are not here.** They belong to the termination policy —
/// `cuda::ForceConverged`, which `cuda::minimizer::Minimize` attaches by default and
/// which the user replaces with `min.add_criterion(cuda::ForceConverged{ftol, …})`. This
/// component measures; it does not decide. That is why it no longer carries five of its
/// six constructor arguments, and why `CG::converged()` is gone: ask the loop
/// (`min.converged()`), which is the thing that actually knows.
///
/// A search that finds no lower energy restarts along steepest descent. If that
/// fails too, the atoms stay at the origin and the loop stops without
/// convergence (`cg_line_search_failed`).
///
/// References:
///   Polak & Ribière, ESAIM Math. Modelling Numer. Anal. 3, 35 (1969)
///   Nocedal & Wright, Numerical Optimization, Ch. 5
///
/// @see cuda::minimizer::Minimize for the driver this component plugs into
/// @see cpu::minimizer::CG for the CPU mirror
#pragma once

#include "atomiverse/cuda/component/optimizer.cuh"

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/cg_formula.h"
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "atomiverse/cuda/minimize/internal/line_search.cuh"

namespace ATV::cuda::minimizer
{

/// @brief Polak-Ribière+ or Fletcher–Reeves conjugate-gradient Optimizer.
///
/// Optimizer state (previous positions / gradient / direction) lives in
/// planar 3N `mixed_t` device buffers allocated in `build()` and released
/// in `destroy()` — no allocation in `launch()`. Buffers are zeroed at
/// build so the first step follows the force.
class CG : public cuda::Optimizer
{
  public:
    /// @brief Construct CG optimizer.
    /// @param alpha0  Step size of `LineSearchMode::Fixed` [Angstrom^2/eV] (default 0.01).
    /// @param formula Direction recurrence (default Polak–Ribière+).
    explicit CG(double alpha0 = 0.01, ATV::minimizer::CGFormula formula = ATV::minimizer::CGFormula::PolakRibierePlus)
        : alpha0_(alpha0), formula_(formula)
    {
        set_line_search();
    }

    /// @brief Select the line-search policy. Call before `build()`.
    ///
    /// `StrongWolfe` and `Armijo` search along the direction from a multiplier
    /// of 1, with 20 force evaluations at most. `Fixed` moves by `alpha0`
    /// without a trial or a displacement cap, so `alpha0` times the largest
    /// force must stay well below the shortest interaction length.
    /// @param mode      Fixed / Armijo / StrongWolfe (default StrongWolfe).
    /// @param c1        Sufficient-decrease constant in (0,1) (default 1e-4).
    /// @param c2        Wolfe curvature constant, c1<c2<1 (default 0.1).
    /// @param max_step  Largest trial displacement [Å] (default 0.2).
    /// @param min_alpha Smallest Armijo multiplier (default 1e-8).
    /// @throws std::invalid_argument when a value is out of range.
    void set_line_search(LineSearchMode mode = LineSearchMode::StrongWolfe, double c1 = 1e-4, double c2 = 0.1,
                         double max_step = 0.2, double min_alpha = 1e-8)
    {
        ATV::minimizer::internal::require_line_search(
            "CG", c1, mode == LineSearchMode::StrongWolfe ? std::optional(c2) : std::nullopt, max_step, min_alpha);
        rule_ = {mode, c1, c2, max_step, min_alpha, 20};
    }

    /// @brief Component name.
    /// @return "cg".
    [[nodiscard]] std::string name() const override { return "cg"; }
    [[nodiscard]] Role role() const override { return 0; }

    /// @brief Structural role of this component.
    /// @return ComponentRole::Optimizer.
    /* role via Optimizer base */

    /// @brief Default bindings: direction, line search, measurement.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::line_search, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    /// @brief Allocate + zero the optimizer state buffers.
    void build(const BuildContext& ctx) override;

    /// @brief Dispatch direction, line search, or convergence measurement.
    void launch(const LaunchContext& ctx) override;

    /// @brief Release all device buffers.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Max force magnitude at the latest convergence check.
    [[nodiscard]] double max_force() const { return conv_.max_force(); }

    /// @brief Per-step optimization trace.
    [[nodiscard]] const std::vector<ATV::minimizer::OptRecord>& trace() const { return trace_; }

  private:
    double alpha0_; ///< Step size of the fixed mode [Angstrom^2/eV].

    ATV::minimizer::CGFormula formula_;
    internal::LineSearchRule rule_;
    internal::LineSearch search_;
    [[nodiscard]] bool searches_() const { return rule_.mode != LineSearchMode::Fixed; }

    int n_ = 0;       ///< Atom count.
    BigInt step_ = 0; ///< Optimizer step counter.

    // Planar [x:0..n, y:n..2n, z:2n..3n] device state, mixed_t precision
    // (position/gradient differences of nearly-equal values would lose
    // too much precision in force_t storage). x_prev holds the
    // reconstructed (primary + correction) coordinate.
    mixed_t* d_xprev_ = nullptr; ///< Pre-step positions (3N).
    mixed_t* d_gprev_ = nullptr; ///< Previous gradient (3N).
    mixed_t* d_dprev_ = nullptr; ///< Previous search direction (3N).
    acc_t* d_pr_ = nullptr;      ///< Device {num, den, beta, g·d_prev, ‖g‖²}.

    ConvCheck conv_;
    std::vector<ATV::minimizer::OptRecord> trace_;
};

} // namespace ATV::cuda::minimizer
