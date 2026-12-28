/// @file cpu/minimize/lbfgs.h
/// @brief minimizer::LBFGS — L-BFGS Optimizer component for the
///        `cpu::minimizer::Minimize` driver (declared in `minimize.h`).
///
/// Two-loop L-BFGS recursion with optional Armijo line search.
/// `Minimize` is the preset that drives the loop; `LBFGS` is the Optimizer
/// component plugged into it.
///
/// **MPI / domain decomposition.** Under multi-rank the component
/// operates on the owned rows `[0, frame.nlocal())` only; every inner
/// product of the two-loop recursion, the step-size cap, the Armijo
/// directional derivative, and the convergence metrics are reduced
/// across ranks (`minimizer/global_reduce.h`), so all ranks take the
/// identical step and reach the identical convergence verdict. Atom
/// migration reshuffles local row indexing, so on every
/// `dd->neighbor_generation` bump the curvature history and the
/// displacement reference are discarded (the next step restarts as
/// steepest descent) — convergence is unaffected, only its rate.
///
/// Usage:
/// @code
///   cpu::minimizer::Minimize opt;
///   opt.set_optimizer(cpu::minimizer::LBFGS{memory, alpha, max_ls});
///   opt.add_criterion(cpu::ForceConverged{});   // the convergence policy
///   opt.on(ATV::minimizer::Phase::force)
///      .add(cpu::scf::RHF{cpu::scf::BasisSet::STO3G});
///   opt.on(ATV::minimizer::Phase::end_of_step).add(Thermo{1});
///   opt.build();
///   opt.run(frame, 100);
/// @endcode
///
/// References:
///   Nocedal, Math. Comp. 35, 773 (1980) -- L-BFGS algorithm
///   Nocedal & Wright, Numerical Optimization, Ch. 7
#pragma once
#include "atomiverse/core/optimization_record.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/device.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/driver/backend_traits.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/minimize.h"

namespace ATV::cpu::minimizer
{

/// @brief L-BFGS Optimizer component.
///
/// Implements the two-loop recursion to compute search direction, then
/// performs a backtracking line search with Armijo condition.
/// Binds to search_direction + line_search + convergence_check phases.
///
/// At the `convergence_check` phase it **publishes** force / displacement /
/// energy metrics onto `ConvergenceMetrics`; it never judges them. The convergence
/// *policy* is a `Criterion` — by default `cpu::ForceConverged`, which owns
/// the five tolerances (`ftol`, `rms_ftol`, `max_dtol`, `rms_dtol`, `etol`).
/// Changing a tolerance therefore never touches the algorithm:
/// @code
///   opt.add_criterion(cpu::ForceConverged{/*ftol=*/0.02, /*rms_ftol=*/0.01});
/// @endcode
///
/// At step 0: steepest descent (no history). From step 1: L-BFGS direction.
///
/// A line search that finds no acceptable step along the L-BFGS direction
/// resets the curvature history and retries along steepest descent from the
/// same origin. If that fails too, the origin is kept and the loop is asked
/// to stop (`stop_reason() == "lbfgs_line_search_failed"`, not converged);
/// only an evaluator failure during a trial is an exception.
class LBFGS : public cpu::Optimizer
{
  public:
    /// @brief Construct L-BFGS step.
    /// @param memory    Number of correction pairs to store (default 5).
    /// @param alpha0    Initial step size [Angstrom^2/eV] (default 0.01).
    /// @param max_ls    Maximum backtracking attempts per step (default 10).
    explicit LBFGS(int memory = 5, double alpha0 = 0.01, int max_ls = 10);

    /// @brief Select the line-search policy used at the `line_search` phase.
    ///
    /// In `StrongWolfe` (default) and `Armijo` modes, L-BFGS searches
    /// along the quasi-Newton direction `p = -H g`. It evaluates trial
    /// geometries `x_k + alpha p` by replaying
    /// the force phase through `Context::reeval_forces`, and `alpha` is the
    /// dimensionless multiplier on `p` (initial trial 1.0). `StrongWolfe`
    /// enforces N&W conditions 3.7a+3.7b (so `yᵀs > 0` is automatic and every
    /// stored curvature pair is valid); `Armijo` enforces only 3.6a (energy
    /// per trial, no gradient). `Fixed` reproduces the legacy step
    /// `x -= min(alpha0, cap)·(-p)` with no trial evaluation.
    ///
    /// In both search modes, if forces cancel to roundoff at the starting
    /// geometry and the predicted energy drop is below floating-point
    /// resolution, L-BFGS can skip trial evaluations for up to two initial
    /// measurements at unchanged coordinates. This lets the convergence
    /// criterion check the energy change. If the criterion asks to continue,
    /// the usual line search resumes for a nonzero descent direction.
    ///
    /// Must be called before `opt.build()`.
    /// @param mode      Fixed / Armijo / StrongWolfe (default StrongWolfe).
    /// @param c1        Sufficient-decrease constant in (0,1) (default 1e-4).
    /// @param c2        Wolfe curvature constant, c1<c2<1 (default 0.9).
    /// @param max_step  Max trial displacement [Å]; caps alpha (default 0.2).
    /// @param min_alpha Alpha floor before giving up (default 1e-8).
    /// @throws std::invalid_argument when a value is out of range.
    void set_line_search(LineSearchMode mode = LineSearchMode::StrongWolfe, double c1 = 1e-4, double c2 = 0.9,
                         double max_step = 0.2, double min_alpha = 1e-8);

    [[nodiscard]] std::string name() const override { return "lbfgs"; }
    /* role via Optimizer base */

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::line_search, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Current max force magnitude.
    [[nodiscard]] double max_force() const { return max_force_; }

    /// @brief Line searches rescued by resetting the curvature history and
    ///        retrying along steepest descent (since `build()`).
    [[nodiscard]] int line_search_recoveries() const { return ls_recoveries_; }

    /// @brief Per-step optimization trace.
    [[nodiscard]] const std::vector<ATV::minimizer::OptRecord>& trace() const { return trace_; }

  private:
    std::optional<int> mobile_;
    internal::FixedReactions reactions_;
    int memory_;
    double alpha0_;
    int max_ls_;

    /// @brief Curvature history + the two-loop recursion.
    ///
    /// Works on a plain vector and knows nothing about atoms: the band
    /// optimizer in `cpu/path/` uses it too.
    std::unique_ptr<LbfgsHistory> hist_;

    std::vector<double> direction_; ///< Search direction (this component's own).
    bool x_prev_valid_ = false;     ///< False after migration reshuffles rows.

    // Per-step workspaces, sized once in build() — no launch() allocation.
    std::vector<double> x_ws_;
    std::vector<double> g_ws_;

    /// @brief The active LaunchContext, re-pointed every `launch()`.
    ///
    /// Exists solely so `reduce_()` can reach MPI on behalf of `hist_`, whose Reducer
    /// must not know what a Context is. Never outlives the launch that set it.
    const cpu::LaunchContext* ls_ctx_ = nullptr;

    /// @brief Choose the step length along `direction_` and move.
    void line_search_(const cpu::LaunchContext& ctx, const internal::TrialRows& rows);

    /// @brief The all-reduce handed to `LbfgsHistory` — MPI under DD, identity serial.
    [[nodiscard]] double reduce_(double v) const;

    /// @brief `direction_ = -g_ws_` over `[0, dim)`, returning the local
    /// partials `gᵀg` and `max|direction_|` from the same pass (unreduced).
    void steepest_descent_(int dim, double& gg, double& dir_max);

    /// @brief Last observed `dd->neighbor_generation`; a bump means atom
    /// migration reshuffled local rows → history must be discarded.
    std::uint64_t last_generation_ = ~std::uint64_t{0};
    double max_force_ = 0;
    double energy_prev_ = 0;
    BigInt step_ = 0;

    // Line search. Default StrongWolfe; `set_line_search()` overrides.
    LineSearchMode ls_mode_ = LineSearchMode::StrongWolfe;
    double ls_c1_ = 1e-4;        // Sufficient-decrease constant (3.6a/3.7a).
    double ls_c2_ = 0.9;         // Wolfe curvature constant (3.7b); 0.9 for QN.
    double ls_contract_ = 0.5;   // Armijo backtracking factor.
    double ls_max_step_ = 0.2;   // Max trial displacement [Å] (caps alpha).
    double ls_min_alpha_ = 1e-8; // Alpha floor.
    // Carry-over from the search_direction phase to the line_search phase
    // within a single optimization step (all globally reduced under MPI):
    double ls_phi0_ = 0;    // phi(0) = energy at x_prev_ [eV].
    double ls_gd0_ = 0;     // phi'(0) = g . direction (< 0 on descent).
    double ls_dir_max_ = 0; // global max|direction| component, for the cap.

    /// True when this step's direction is steepest descent (no curvature
    /// pair, or the quasi-Newton direction was not a descent direction).
    bool steepest_ = true;
    /// Line searches rescued by a history reset and a steepest-descent retry.
    int ls_recoveries_ = 0;

    // Optimization trace
    std::vector<ATV::minimizer::OptRecord> trace_;
};

} // namespace ATV::cpu::minimizer
