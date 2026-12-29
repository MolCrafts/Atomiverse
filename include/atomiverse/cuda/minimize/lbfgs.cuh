/// @file cuda/minimize/lbfgs.cuh
/// @brief cuda::minimizer::LBFGS — L-BFGS Optimizer component.
///
/// CUDA mirror of `cpu::minimizer::LBFGS`: two-loop recursion and a line
/// search, hot-swappable inside `cuda::minimizer::Minimize` next to `CG` /
/// `SteepestDescent`.
///
/// Execution model: the whole iteration is device-resident. The curvature test
/// and the pair ring live on the device: a candidate pair is staged in a spare
/// buffer and swapped in only when y·s > 1e-10, so a rejected pair never
/// overwrites the oldest stored one. The recursion launches a fixed
/// `2 memory + 1` vector passes (each update fused with the next inner product,
/// y·y cached per pair; passes beyond the stored count exit at once), so the
/// launch sequence does not depend on device state. The line search is a loop
/// the device controls (`internal/line_search.cuh`).
///
/// **Tolerances are not here.** They belong to the termination policy —
/// `cuda::ForceConverged`, which `cuda::minimizer::Minimize` attaches by default and
/// which the user replaces with `min.add_criterion(cuda::ForceConverged{ftol, …})`. This
/// component measures (all five metrics: max/RMS force, max/RMS displacement, energy
/// change) and publishes them; it does not decide. Hence five fewer constructor
/// arguments, and no `LBFGS::converged()` — ask the loop (`min.converged()`).
///
/// At step 0: steepest descent (no history). From step 1: L-BFGS direction. A
/// search that finds no lower energy clears the history and retries along
/// steepest descent. If that fails too, the atoms stay at the origin and the
/// loop stops without convergence (`lbfgs_line_search_failed`).
///
/// References:
///   Nocedal, Math. Comp. 35, 773 (1980) — L-BFGS algorithm
///   Nocedal & Wright, Numerical Optimization, Ch. 7
///
/// @see cuda::minimizer::Minimize for the driver this component plugs into
/// @see cpu::minimizer::LBFGS for the CPU mirror
#pragma once

#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "atomiverse/cuda/minimize/internal/line_search.cuh"

namespace ATV::cuda::minimizer
{

/// @brief L-BFGS Optimizer component (two-loop recursion on device).
class LBFGS : public cuda::Optimizer
{
  public:
    /// @brief Construct L-BFGS step.
    /// @param memory    Number of correction pairs to store (default 5).
    /// @param alpha0    Step size of `LineSearchMode::Fixed` [Angstrom^2/eV] (default 0.01).
    /// @param max_ls    Force evaluations of one line search (default 10).
    explicit LBFGS(int memory = 5, double alpha0 = 0.01, int max_ls = 10) : memory_(memory), alpha0_(alpha0)
    {
        rule_.budget = max_ls;
    }

    /// @brief Select the line-search policy. Call before `build()`.
    ///
    /// `StrongWolfe` and `Armijo` start at the full quasi-Newton step, a
    /// dimensionless multiplier of 1. `Fixed` moves by `alpha0`, capped at 0.1
    /// Angstrom, without a trial.
    /// @param mode      Fixed / Armijo / StrongWolfe (default StrongWolfe).
    /// @param c1        Sufficient-decrease constant in (0,1) (default 1e-4).
    /// @param c2        Wolfe curvature constant, c1<c2<1 (default 0.9).
    /// @param max_step  Largest trial displacement [Å] (default 0.2).
    /// @param min_alpha Smallest Armijo multiplier (default 1e-8).
    /// @throws std::invalid_argument when a value is out of range.
    void set_line_search(LineSearchMode mode = LineSearchMode::StrongWolfe, double c1 = 1e-4, double c2 = 0.9,
                         double max_step = 0.2, double min_alpha = 1e-8)
    {
        ATV::minimizer::internal::require_line_search(
            "LBFGS", c1, mode == LineSearchMode::StrongWolfe ? std::optional(c2) : std::nullopt, max_step, min_alpha);
        rule_ = {mode, c1, c2, max_step, min_alpha, rule_.budget};
    }

    /// @brief Component name.
    /// @return "lbfgs".
    [[nodiscard]] std::string name() const override { return "lbfgs"; }
    [[nodiscard]] Role role() const override { return 0; }

    /// @brief Structural role of this component.
    /// @return ComponentRole::Optimizer.
    /* role via Optimizer base */

    /// @brief Default bindings: direction, bounded line search, measurement.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::line_search, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    /// @brief Allocate + zero history and scratch device buffers.
    void build(const BuildContext& ctx) override;

    /// @brief Dispatch direction, line search, or convergence measurement.
    void launch(const LaunchContext& ctx) override;

    /// @brief Release all device + pinned buffers.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Max force magnitude at the latest convergence check.
    [[nodiscard]] double max_force() const { return conv_.max_force(); }

    /// @brief Per-step optimization trace.
    [[nodiscard]] const std::vector<ATV::minimizer::OptRecord>& trace() const { return trace_; }

  private:
    int memory_;    ///< Correction-pair capacity.
    double alpha0_; ///< Step size of the fixed mode [Angstrom^2/eV].

    internal::LineSearchRule rule_;
    internal::LineSearch search_;
    [[nodiscard]] bool searches_() const { return rule_.mode != LineSearchMode::Fixed; }

    int n_ = 0;  ///< Atom count.
    int n3_ = 0; ///< 3 * n_.

    // Planar [x:0..n, y:n..2n, z:2n..3n] device buffers, mixed_t precision
    // (s = x − x_prev and y = g − g_prev are differences of nearly-equal
    // values; force_t storage would destroy the curvature information).
    // Positions are the reconstructed (primary + correction) coordinates, so
    // a rollback from x_prev restores both stored columns exactly. Every
    // reduction target is acc_t.
    mixed_t* d_x_ = nullptr;     ///< Current packed positions (3N).
    mixed_t* d_g_ = nullptr;     ///< Current packed gradient −F (3N).
    mixed_t* d_xprev_ = nullptr; ///< Positions at the last accepted step (3N).
    mixed_t* d_gprev_ = nullptr; ///< Gradient at the last accepted step (3N).
    mixed_t* d_s_ = nullptr;     ///< Position-difference ring (memory × 3N).
    mixed_t* d_y_ = nullptr;     ///< Gradient-difference ring (memory × 3N).
    mixed_t* d_q_ = nullptr;     ///< Two-loop scratch q → r (3N).
    mixed_t* d_dir_ = nullptr;   ///< Search direction (3N, persists for rollback).
    mixed_t* d_alpha_ = nullptr; ///< Two-loop a_k scalars (memory).
    acc_t* d_dot_ = nullptr;     ///< Per-iteration reductions (y·s, y·y, max|d|,
                                 ///< one inner product per two-loop pass).
    int n_dots_ = 0;
    /// Device pair ring: {n_stored, oldest, spare} then slot[memory]. The
    /// curvature test and the ring bookkeeping run on the device.
    int* d_ring_state_ = nullptr;
    acc_t* d_rho_ = nullptr; ///< 1/(y·s) then y·y per pair buffer.
    /// The search-direction iteration, captured once without and once with
    /// a candidate pair.
    GraphRing graphs_[2];

    BigInt step_ = 0;
    bool has_prev_ = false;

    ConvCheck conv_;
    std::vector<ATV::minimizer::OptRecord> trace_;
};

} // namespace ATV::cuda::minimizer
