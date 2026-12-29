/// @file cpu/minimize/cg.cpp
/// @brief Nonlinear CG step; publishes ConvergenceMetrics (mirrors LBFGS).
///        MPI-aware: owned-row loops + cross-rank reductions.

#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/minimize/internal/step_parameters.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/internal/optimizer_step.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/minimize/vector_loop.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::minimizer
{

CG::CG(double alpha0, ATV::minimizer::CGFormula formula) : alpha0_(alpha0), formula_(formula) {}

double CG::steepest_descent_(const std::vector<double>& g, std::vector<double>& d, int dim)
{
    const double* __restrict gp = g.data();
    double* __restrict dp = d.data();
    double gg = 0;
#pragma omp parallel for simd schedule(static) reduction(+ : gg) if (parallel : dim >= kParallelMinElements)
    for (int k = 0; k < dim; ++k)
    {
        dp[k] = -gp[k];
        gg += gp[k] * gp[k];
    }
    return gg;
}

void CG::set_line_search(LineSearchMode mode, double c1, double c2, double max_step, double min_alpha)
{
    ATV::minimizer::internal::require_line_search(
        "CG", c1, mode == LineSearchMode::StrongWolfe ? std::optional(c2) : std::nullopt, max_step, min_alpha);
    ls_mode_ = mode;
    ls_c1_ = c1;
    ls_c2_ = c2;
    ls_max_step_ = max_step;
    ls_min_alpha_ = min_alpha;
}

void CG::build(const cpu::BuildContext& ctx)
{
    mask_.build(ctx.frame, ctx.runtime.mpi_size > 1 || multi_rank_dd(ctx.runtime));
    // Capacity-sized buffers (atoms.size() ≥ n_local under multi-rank) —
    // all per-step work happens here, no allocation in launch().
    const int dim = ctx.frame.nlocal() * 3;
    x_prev_.assign(dim, 0.0);
    g_prev_.assign(dim, 0.0);
    d_prev_.assign(dim, 0.0);
    x_ws_.assign(dim, 0.0);
    reactions_.force.resize(mask_.data() ? dim : 0);
    reactions_.images.resize(mask_.data() ? dim : 0);
    g_ws_.assign(dim, 0.0);
    d_ws_.assign(dim, 0.0);
    has_prev_ = false;
    x_prev_valid_ = false;
    step_ = 0;
    last_generation_ = internal::kNoGeneration;
    trace_.clear();
}

// search_direction (this step) stored the CG direction in d_prev_, the
// origin geometry in x_prev_, and the descent slope/origin energy. Here we
// pick the step length and write x_prev_ + alpha*d_prev_; the driver's
// force phase (next) recomputes forces/energy at that geometry.
void CG::line_search_(const cpu::LaunchContext& ctx, const internal::TrialRows& rows)
{
    auto& f = ctx.frame;
    const int n = rows.n;
    const int dim = 3 * n;
    const AccReal* __restrict fx = rows.fx;
    const AccReal* __restrict fy = rows.fy;
    const AccReal* __restrict fz = rows.fz;
    // Fixed mode (or no re-eval handle): single step x + alpha0*d.
    if (ls_mode_ == LineSearchMode::Fixed || !ctx.runtime.opt.reeval_forces)
    {
        rows.move(x_prev_.data(), d_prev_.data(), alpha0_, reactions_);
        return;
    }
    if (!(ls_gd0_ < 0))
        return; // step 0 / degenerate — leave geometry to the conv. check

    // Last trial evaluated with forces (see LBFGS: trial-force reuse).
    double last_alpha = 0;
    bool last_valid = false;
    LsSample last_sample;
    auto phi = [&](double alpha, bool need_slope) -> LsSample {
        if (last_valid && alpha == last_alpha)
            return last_sample;
        last_valid = false;
        rows.move(x_prev_.data(), d_prev_.data(), alpha, reactions_);
        ctx.runtime.opt.reeval_forces(need_slope);
        if (need_slope)
            require_finite_forces(ctx, fx, fy, fz);
        last_alpha = alpha;
        last_valid = need_slope;
        last_sample.f = f.meta.get(kEnergy);
        double gd_local = 0;
        const double* __restrict dir = d_prev_.data();
#pragma omp parallel for simd schedule(static) reduction(+ : gd_local) if (parallel : n >= kParallelMinElements)
        for (int i = 0; i < n; ++i)
        {
            gd_local += -fx[i] * dir[i * 3 + 0] + -fy[i] * dir[i * 3 + 1] + -fz[i] * dir[i * 3 + 2];
        }
        last_sample.dphi = global_sum(ctx, gd_local);
        return last_sample;
    };

    auto search = [&]() -> LineSearchResult {
        const double cap_now = (ls_dir_max_ > 1e-20) ? ls_max_step_ / ls_dir_max_ : 1.0;
        const double alpha_max = std::max(cap_now, ls_min_alpha_);
        const double alpha_init = std::min(1.0, alpha_max);
        if (ls_mode_ == LineSearchMode::StrongWolfe)
        {
            const bool projected = mask_.free_count(n) < dim;
            double initial = alpha_init;
            int budget = 20;
            if (projected)
            {
                // Locked coordinates can leave a large constant energy. Locate the zero of the
                // directional derivative by a secant step before energy differences round away.
                // This is exact on a quadratic and preserves CG conjugacy. Limit extrapolation
                // to one bracket expansion and check the candidate with the usual Wolfe search.
                const auto trial = phi(alpha_init, true);
                const double change = trial.dphi - ls_gd0_;
                if (std::isfinite(trial.f) && change > 0)
                {
                    const double estimate = alpha_init * (-ls_gd0_ / change);
                    if (estimate >= 0.1 * alpha_init && estimate < alpha_max && estimate <= 2 * alpha_init)
                        initial = estimate;
                }
                --budget;
            }
            return detail::optimizer_wolfe(phi, projected, ls_phi0_, ls_gd0_, initial, ls_c1_, ls_c2_, budget,
                                           alpha_max);
        }
        return armijo_backtrack(phi, ls_phi0_, ls_gd0_, alpha_init, ls_c1_, ls_contract_, /*max_evals=*/20,
                                ls_min_alpha_);
    };
    // Trials never own the accepted geometry.
    auto restore_origin = [&] {
        rows.restore(x_prev_.data(), g_prev_.data(), reactions_);
        last_valid = false;
    };
    LineSearchResult lr;
    bool accepted = false;
    try
    {
        const internal::TrialScope trial(ctx.runtime);
        lr = search();
        accepted = lr.ok || lr.sufficient_decrease;
        bool steepest = true;
        for (int j = 0; j < dim && steepest; ++j)
            steepest = d_prev_[j] == -g_prev_[j];
        if (!accepted && global_max(ctx, steepest ? 0.0 : 1.0) > 0.0)
        {
            // Restart conjugacy: retry once along steepest descent.
            restore_origin();
            const double gg = steepest_descent_(g_prev_, d_prev_, dim);
            ls_gd0_ = -global_sum(ctx, gg);
            ls_dir_max_ = global_max(ctx, max_abs_local(g_prev_.data(), dim));
            ATV_INFO("[cg] step={} line search failed; restarting along "
                     "steepest descent",
                     step_);
            if (ls_gd0_ < 0)
            {
                lr = search();
                accepted = lr.ok || lr.sufficient_decrease;
            }
        }
    }
    catch (...)
    {
        restore_origin();
        throw;
    }
    if (!accepted)
    {
        // No lower energy along steepest descent either: keep the origin
        // and stop without convergence (a result, not an error).
        restore_origin();
        if (IterationStatus* status = ctx.runtime.loop.status)
        {
            status->stop_requested = true;
            status->reason = "cg_line_search_failed";
        }
        ATV_WARN("[cg] step={} line search failed along steepest descent; "
                 "stopping without convergence",
                 step_);
        return;
    }

    // Accepted step == last trial evaluated: keep its forces when every
    // force-phase op is trial-invariant. Otherwise the normal force phase
    // evaluates this selected geometry and stages its electronic history
    // for the enclosing physical-step transaction.
    const double alpha = lr.alpha;
    if (ctx.runtime.opt.trial_forces_reusable && last_valid && alpha == last_alpha)
    {
        ctx.runtime.opt.forces_current = true;
        return;
    }
    rows.move(x_prev_.data(), d_prev_.data(), alpha, reactions_);
}

void CG::launch(const cpu::LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const int dim = n * 3;
    const internal::TrialRows rows{f, n, mask_.data()};
    require_finite_forces(ctx, rows.fx, rows.fy, rows.fz);

    // Capacity growth is the one legal re-allocation point.
    if (dim > static_cast<int>(x_ws_.size()))
    {
        x_prev_.resize(dim, 0.0);
        g_prev_.resize(dim, 0.0);
        d_prev_.resize(dim, 0.0);
        x_ws_.resize(dim, 0.0);
        g_ws_.resize(dim, 0.0);
        d_ws_.resize(dim, 0.0);
    }

    // Migration reshuffles local rows → previous-step vectors are keyed to
    // dead indexing; restart as steepest descent. Rank-uniform: the
    // generation bump is lockstep on every rank (`Comm::exchange`).
    if (internal::rows_migrated(ctx, last_generation_))
    {
        has_prev_ = false;
        x_prev_valid_ = false;
        ATV_DEBUG("[cg] migration detected (gen {}) — restarting as "
                  "steepest descent",
                  last_generation_);
    }

    // ── Convergence check ──────────────────────────────────────────────
    if (ctx.at(ATV::minimizer::Phase::convergence_check))
    {
        const double* previous = step_ > 0 && x_prev_valid_ ? x_prev_.data() : nullptr;
        const auto rec = internal::measure_step(ctx, step_, mask_, previous,
                                                trace_.empty() ? std::nullopt : std::optional(energy_prev_));
        trace_.push_back(rec);
        max_force_ = rec.max_force;
        energy_prev_ = rec.energy;
        ATV_INFO("[cg] step={} energy_eV={:.6f} max_force_eVA={:.6f} "
                 "rms_force_eVA={:.6f} max_disp_A={:.6e} rms_disp_A={:.6e} "
                 "dE_eV={:.6e}",
                 step_, rec.energy, rec.max_force, rec.rms_force, rec.max_displacement, rec.rms_displacement,
                 rec.energy_change);
        return;
    }

    if (ctx.at(ATV::minimizer::Phase::line_search))
    {
        line_search_(ctx, rows);
        return;
    }

    // ── Search direction ──────────────────────────────
    auto& g = g_ws_;
    auto& x = x_ws_;
    rows.capture(x.data(), g.data(), reactions_);

    auto& d = d_ws_;
    if (!has_prev_)
    {
        // Step 0: steepest descent.
#pragma omp parallel for schedule(static) if (dim >= kParallelMinElements)
        for (int k = 0; k < dim; ++k)
            d[k] = -g[k];
    }
    else
    {
        // Reduce the products together so every rank uses the same β.
        const double* __restrict gc = g.data();
        const double* __restrict gp = g_prev_.data();
        const double* __restrict dp = d_prev_.data();
        double num = 0;
        double den = 0;
        double beta = 0.0;
        if (formula_ == ATV::minimizer::CGFormula::FletcherReeves)
        {
            double slope = 0;
#pragma omp parallel for simd schedule(static)                                                                         \
    reduction(+ : num, den, slope) if (parallel : dim >= kParallelMinElements)
            for (int k = 0; k < dim; ++k)
            {
                num += gc[k] * gc[k];
                den += gp[k] * gp[k];
                slope += gc[k] * dp[k];
            }
            double products[] = {num, den, slope};
            global_sum(ctx, products, 3);
            beta = ATV::minimizer::internal::fletcher_reeves_beta(products[0], products[1], products[2]);
        }
        else
        {
#pragma omp parallel for simd schedule(static) reduction(+ : num, den) if (parallel : dim >= kParallelMinElements)
            for (int k = 0; k < dim; ++k)
            {
                num += gc[k] * (gc[k] - gp[k]);
                den += gp[k] * gp[k];
            }
            double nd[2] = {num, den};
            global_sum(ctx, nd, 2);
            beta = nd[1] > 0.0 ? std::max(0.0, nd[0] / nd[1]) : 0.0;
        }
        double* __restrict dc = d.data();
#pragma omp parallel for simd if (parallel : dim >= kParallelMinElements) schedule(static)
        for (int k = 0; k < dim; ++k)
            dc[k] = -gc[k] + beta * dp[k];
    }

    // Descent precheck: CG does not always yield a descent direction (N&W
    // §5.2). Reset to steepest descent if g·d ≥ 0. Globally reduced.
    double gd0 = global_sum(ctx, dot_local(g.data(), d.data(), dim));
    if (!(gd0 < 0))
        gd0 = -global_sum(ctx, steepest_descent_(g, d, dim));

    // Global max|d| for the displacement cap.
    ls_dir_max_ = global_max(ctx, max_abs_local(d.data(), dim));
    ls_gd0_ = gd0;
    ls_phi0_ = f.meta.get(kEnergy);

    // Save state for next iteration (buffer swaps — no copies, no allocs).
    // After the swap the current direction is in d_prev_ and the origin
    // geometry in x_prev_, which the line_search phase reads.
    std::swap(x_prev_, x_ws_);
    std::swap(g_prev_, g_ws_);
    std::swap(d_prev_, d_ws_);
    has_prev_ = true;
    x_prev_valid_ = true;
    ++step_;
}

} // namespace ATV::cpu::minimizer
