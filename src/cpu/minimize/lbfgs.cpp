/// @file cpu/minimize/lbfgs.cpp
/// @brief L-BFGS step implementation: two-loop recursion + in-step line
///        search + multi-criteria convergence. MPI-aware: owned-row loops +
///        cross-rank reductions.

#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/minimize/global_reduce.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/minimize/vector_loop.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ATV {
namespace cpu {
namespace minimizer {

LBFGS::LBFGS(int memory, double alpha0, int max_ls)
    : memory_(memory), alpha0_(alpha0), max_ls_(max_ls) {}

void LBFGS::steepest_descent_(int dim, double& gg, double& dir_max) {
    const double* __restrict g = g_ws_.data();
    double* __restrict d = direction_.data();
    double sum = 0;
#pragma omp parallel for simd schedule(static)                                 \
    reduction(+ : sum) if (parallel : dim >= kParallelMinElements)
    for (int j = 0; j < dim; ++j) {
        d[j] = -g[j];
        sum += g[j] * g[j];
    }
    gg = sum;
    dir_max = max_abs_local(g, dim); // |d_j| = |g_j|
}

double LBFGS::reduce_(double v) const {
    // `hist_` must not know MPI exists — that coupling is exactly what welded the
    // two-loop recursion to the frame. So the all-reduce is bound here, where a
    // LaunchContext is in scope, and handed to the history as a plain double->double.
    return ls_ctx_ ? global_sum(*ls_ctx_, v) : v;
}

LBFGS& LBFGS::line_search(LineSearchMode mode, double c1, double c2,
                          double max_step, double min_alpha) {
    ls_mode_ = mode;
    ls_c1_ = c1;
    ls_c2_ = c2;
    ls_max_step_ = max_step;
    ls_min_alpha_ = min_alpha;
    return *this;
}

void LBFGS::build(const cpu::BuildContext& ctx) {
    mobile_ = internal::mobile_count(ctx.frame, multi_rank_dd(ctx.runtime));
    // Size every buffer to the frame's allocated capacity: under multi-rank
    // `atoms.size()` is the backing-store capacity (≥ n_local + n_ghost), so
    // the owned-row count can never outgrow it. All per-step work happens in
    // these build-time buffers — no allocation in launch().
    const int n = ctx.frame.nlocal();
    // A valid domain-decomposed rank may own zero atoms. It must still build
    // the optimizer and enter every collective in lockstep with non-empty
    // ranks. Keep one inert storage element so LbfgsHistory's pointer-based
    // zero-length operations receive a valid address; launch() continues to
    // use the exact local dimension (zero on that rank).
    const int dim = std::max(n * 3, 1);

    // The curvature history + two-loop recursion live in LbfgsHistory, which knows
    // nothing about atoms — the band optimizer in cpu/path/ is its second caller.
    // The Reducer is bound HERE, at the one place that has an MPI-aware LaunchContext:
    // the recursion itself must not know MPI exists, which is what made it extractable.
    hist_ = std::make_unique<LbfgsHistory>(
        memory_, dim, [this](double v) { return reduce_(v); });

    direction_.assign(dim, 0);
    x_ws_.assign(dim, 0);
    reactions_.resize(mobile_ ? dim : 0);
    g_ws_.assign(dim, 0);

    x_prev_valid_ = false;
    energy_prev_ = 0;
    step_ = 0;
    ls_phi0_ = 0;
    ls_gd0_ = 0;
    ls_dir_max_ = 0;
    last_generation_ = ~std::uint64_t{0};
    trace_.clear();
    steepest_ = true;
    ls_recoveries_ = 0;

    const char* mode_name = (ls_mode_ == LineSearchMode::StrongWolfe)
                                ? "strong_wolfe"
                            : (ls_mode_ == LineSearchMode::Armijo) ? "armijo"
                                                                   : "fixed";
    ATV_INFO("[lbfgs] build memory={} alpha0={:.6f} max_ls={} line_search={}",
             memory_, alpha0_, max_ls_, mode_name);
}

void LBFGS::launch(const cpu::LaunchContext& ctx) {
    auto& f = ctx.frame;
    // The history's Reducer closes over `this` and reads this pointer: the recursion
    // needs an all-reduce but must not know what a LaunchContext is. Re-pointed every
    // launch because the context is a per-call reference, never a stored one.
    ls_ctx_ = &ctx;
    const int n = owned_count(ctx);
    const int* fixed = mobile_ ? f.span(internal::kAtomFixed).data() : nullptr;
    const int dim = n * 3;

    // Hoisted once for all three phases below (convergence_check, line_search,
    // search_direction) -- the launch-boundary rule.
    StorageReal* __restrict sp_x = f.span(kAtom_x);
    StorageReal* __restrict sp_y = f.span(kAtom_y);
    StorageReal* __restrict sp_z = f.span(kAtom_z);
    AccReal* __restrict sp_fx = f.span(kAtom_fx);
    AccReal* __restrict sp_fy = f.span(kAtom_fy);
    AccReal* __restrict sp_fz = f.span(kAtom_fz);
    require_finite_forces(ctx, sp_fx, sp_fy, sp_fz);

    // Capacity growth (driver-level rebuild_frame after a migration influx)
    // is the one legal re-allocation point.
    if (dim > static_cast<int>(x_ws_.size())) {
        hist_->grow(dim);
        direction_.resize(dim, 0);
        x_ws_.resize(dim, 0);
        g_ws_.resize(dim, 0);
    }

    // Atom migration reshuffles local row indexing: curvature history and
    // previous-step state key off row order and must be discarded.
    // `neighbor_generation` is bumped in lockstep on every rank by
    // `Comm::exchange`, so this reset stays rank-uniform.
    {
        const auto* dd = ctx.runtime.md.dd;
        const std::uint64_t gen =
            (cpu::multi_rank_dd(ctx.runtime)) ? dd->neighbor_generation : 0;
        if (gen != last_generation_) {
            if (last_generation_ != ~std::uint64_t{0}) {
                hist_->reset();
                x_prev_valid_ = false;
                ATV_DEBUG("[lbfgs] migration detected (gen {}) — history "
                          "reset, restarting as steepest descent",
                          gen);
            }
            last_generation_ = gen;
        }
    }

    // ── Convergence check phase ──────────────────────────────────────
    if (ctx.at(ATV::minimizer::Phase::convergence_check)) {
        double sum_f2 = 0, max_f2 = 0;
        force_norms_local(sp_fx, sp_fy, sp_fz, n, sum_f2, max_f2, fixed);
        const double local_max_force = std::sqrt(max_f2);

        const bool disp_valid = step_ > 0 && x_prev_valid_;
        const auto& xp = hist_->x_prev();
        double local_max_disp = 0;
        double sum_d2 = 0;
        if (disp_valid)
            displacement_norms_local(sp_x, sp_y, sp_z, xp.data(), n, sum_d2,
                                     local_max_disp, fixed);

        double sums[3] = {sum_f2, sum_d2,
                          static_cast<double>(mobile_.value_or(n))};
        global_sum(ctx, sums, 3);
        double maxs[2] = {local_max_force, local_max_disp};
        global_max(ctx, maxs, 2);

        const double n_global = std::max(sums[2], 1.0);
        max_force_ = maxs[0];
        const double rms_force = std::sqrt(sums[0] / (3 * n_global));
        const double max_disp = maxs[1];
        const double rms_disp =
            disp_valid ? std::sqrt(sums[1] / (3 * n_global)) : double(0);
        const double energy_change =
            (!trace_.empty()) ? std::abs(f.meta.get(kEnergy) - energy_prev_)
                              : double(1e30);

        ATV::minimizer::OptRecord rec;
        rec.step = step_;
        rec.energy = f.meta.get(kEnergy);
        rec.max_force = max_force_;
        rec.rms_force = rms_force;
        rec.max_displacement = max_disp;
        rec.rms_displacement = rms_disp;
        rec.energy_change = energy_change;
        trace_.push_back(rec);

        // PUBLISH, do not decide. The optimizer measures; a Criterion judges
        // (cpu/driver/criteria.h). Until this line, LBFGS carried five convergence
        // tolerances in its constructor and wrote `outer_status.converged = true`
        // itself — so the criteria could not be changed without touching the algorithm,
        // CG had to duplicate the identical five-way test, and a nested optimizer's
        // convergence stopped the ENCLOSING loop. That last one shipped twice.
        if (ConvergenceMetrics* m = ctx.runtime.loop.metrics) {
            m->energy = f.meta.get(kEnergy);
            m->max_force = max_force_;
            m->rms_force = rms_force;
            m->max_displacement = max_disp;
            m->rms_displacement = rms_disp;
            m->energy_change = energy_change;
            m->has_displacement = disp_valid;
        }

        ATV_INFO("[lbfgs] step={} energy_eV={:.6f} max_force_eVA={:.6f} "
                 "rms_force_eVA={:.6f} max_disp_A={:.6e} rms_disp_A={:.6e} "
                 "dE_eV={:.6e}",
                 step_, f.meta.get(kEnergy), max_force_, rms_force, max_disp,
                 rms_disp, energy_change);

        energy_prev_ = f.meta.get(kEnergy);
        return;
    }

    // ── Line-search phase ────────────────────────────────────────────
    //
    // search_direction (run first this step) has already stored `direction_`,
    // the descent slope `ls_gd0_ = g.direction`, the origin energy `ls_phi0_`,
    // and the global `ls_dir_max_`. Here we choose the step length and write
    // the accepted geometry x_prev_ + alpha*direction_. The driver's force
    // phase (next) recomputes forces/energy at that geometry for the
    // convergence check, so we do not re-evaluate after committing alpha.
    if (ctx.at(ATV::minimizer::Phase::line_search)) {
        const auto& xp = hist_->x_prev();
        // Fixed mode (or no re-eval handle available): legacy single step.
        if (ls_mode_ == LineSearchMode::Fixed
            || !ctx.runtime.opt.reeval_forces) {
            double alpha = alpha0_;
            if (ls_dir_max_ > 1e-20)
                alpha =
                    std::min(alpha0_, 0.1 / ls_dir_max_); // legacy 0.1 Å cap
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
            for (int i = 0; i < n; ++i) {
                if (fixed && fixed[i])
                    continue;
                sp_x[i] = xp[i * 3 + 0] + alpha * direction_[i * 3 + 0];
                sp_y[i] = xp[i * 3 + 1] + alpha * direction_[i * 3 + 1];
                sp_z[i] = xp[i * 3 + 2] + alpha * direction_[i * 3 + 2];
            }
            return;
        }

        // No descent (step 0, or degenerate): leave the geometry unchanged;
        // the convergence check decides whether we are already at a minimum.
        if (!(ls_gd0_ < 0))
            return;

        // phi(alpha) writes the trial geometry, replays the force phase via
        // the driver's re-eval handle, and returns the globally-reduced
        // energy and directional derivative g(x+alpha p).p.
        // The last trial evaluated with forces: if the search accepts exactly
        // that step, the frame already holds the committed geometry's forces.
        double last_alpha = 0;
        bool last_valid = false;
        const bool projected_wolfe =
            mobile_.value_or(n) < n && ls_mode_ == LineSearchMode::StrongWolfe;
        auto phi = [&](double alpha, bool need_slope) -> LsSample {
            last_valid = false;
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
            for (int i = 0; i < n; ++i) {
                if (fixed && fixed[i])
                    continue;
                sp_x[i] = xp[i * 3 + 0] + alpha * direction_[i * 3 + 0];
                sp_y[i] = xp[i * 3 + 1] + alpha * direction_[i * 3 + 1];
                sp_z[i] = xp[i * 3 + 2] + alpha * direction_[i * 3 + 2];
            }
            ctx.runtime.opt.reeval_forces(need_slope);
            if (need_slope)
                require_finite_forces(ctx, sp_fx, sp_fy, sp_fz);
            last_alpha = alpha;
            last_valid = need_slope;
            LsSample s;
            s.f = f.meta.get(kEnergy); // globally reduced by md::mpi::Reduce
            double gd_local = 0;
            const double* __restrict dir = direction_.data();
#pragma omp parallel for simd schedule(static)                                 \
    reduction(+ : gd_local) if (parallel : n >= kParallelMinElements)
            for (int i = 0; i < n; ++i) {
                gd_local += -sp_fx[i] * dir[i * 3 + 0]
                            + -sp_fy[i] * dir[i * 3 + 1]
                            + -sp_fz[i] * dir[i * 3 + 2];
            }
            s.dphi = global_sum(ctx, gd_local);
            if (projected_wolfe)
                s.f = internal::projected_energy_change(ls_phi0_, s.f, alpha,
                                                        ls_gd0_, s.dphi);
            return s;
        };

        // One line search along the current direction_, its trial step capped
        // at ls_max_step_ so a wild move cannot blow up an expensive (SCF)
        // evaluator (alpha is dimensionless on direction_). A trial evaluator
        // failure is an error (rethrown); an exhausted search is a result.
        auto search = [&]() -> LineSearchResult {
            const double cap_now =
                (ls_dir_max_ > 1e-20) ? ls_max_step_ / ls_dir_max_ : 1.0;
            const double alpha_max = std::max(cap_now, ls_min_alpha_);
            const double alpha_init = std::min(1.0, alpha_max);
            if (ls_mode_ == LineSearchMode::StrongWolfe)
                return strong_wolfe(phi, projected_wolfe ? 0.0 : ls_phi0_,
                                    ls_gd0_, alpha_init, ls_c1_, ls_c2_,
                                    max_ls_, alpha_max);
            return armijo_backtrack(phi, ls_phi0_, ls_gd0_, alpha_init, ls_c1_,
                                    ls_contract_, max_ls_, ls_min_alpha_);
        };
        // Trials never own the accepted geometry: put back the origin,
        // its forces and its energy.
        auto restore_origin = [&] {
            if (fixed)
                f.meta.get(kStress) = origin_stress_;
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
            for (int i = 0; i < n; ++i) {
                if (fixed && fixed[i]) {
                    sp_fx[i] = reactions_[3 * i];
                    sp_fy[i] = reactions_[3 * i + 1];
                    sp_fz[i] = reactions_[3 * i + 2];
                    continue;
                }
                sp_x[i] = xp[i * 3 + 0];
                sp_y[i] = xp[i * 3 + 1];
                sp_z[i] = xp[i * 3 + 2];
                sp_fx[i] = -g_ws_[i * 3 + 0];
                sp_fy[i] = -g_ws_[i * 3 + 1];
                sp_fz[i] = -g_ws_[i * 3 + 2];
            }
            f.meta.get(kEnergy) = ls_phi0_;
            last_valid = false;
        };
        LineSearchResult lr;
        bool accepted = false;
        // Suppress migration while trials replay the force phase (see
        // Context::line_search_trial); halo exchange still refreshes ghosts.
        try {
            struct RestoreTrial {
                cpu::Context& context;
                bool migration, evaluation;
                ~RestoreTrial() {
                    context.opt.line_search_trial = migration;
                    context.exec.trial_evaluation = evaluation;
                }
            } restore{ctx.runtime, ctx.runtime.opt.line_search_trial,
                      ctx.runtime.exec.trial_evaluation};
            ctx.runtime.opt.line_search_trial = true;
            ctx.runtime.exec.trial_evaluation = true;
            lr = search();
            accepted = lr.ok || lr.sufficient_decrease;
            if (!accepted && !steepest_) {
                // As LAMMPS/ASE recover: the curvature history produced a
                // direction the search cannot descend along (noise in the
                // energy, a stale pair). Drop the history and search once
                // more along steepest descent from the same origin.
                restore_origin();
                hist_->reset();
                ++ls_recoveries_;
                double gg = 0, dir_max = 0;
                steepest_descent_(dim, gg, dir_max);
                ls_gd0_ = -global_sum(ctx, gg);
                ls_dir_max_ = global_max(ctx, dir_max);
                ATV_INFO("[lbfgs] step={} line search failed along the "
                         "quasi-Newton direction; history reset, retrying "
                         "steepest descent",
                         step_);
                if (ls_gd0_ < 0) {
                    lr = search();
                    accepted = lr.ok || lr.sufficient_decrease;
                }
            }
        } catch (...) {
            restore_origin();
            throw;
        }
        if (!accepted) {
            // Even steepest descent finds no lower energy within max_ls
            // trials: the origin is kept and the loop is asked to stop. This
            // is a non-converged result, not an error.
            restore_origin();
            if (IterationStatus* status = ctx.runtime.loop.status) {
                status->stop_requested = true;
                status->reason = "lbfgs_line_search_failed";
            }
            ATV_WARN("[lbfgs] step={} line search failed along steepest "
                     "descent; stopping without convergence",
                     step_);
            return;
        }

        const double alpha = lr.alpha;
        // The accepted step is the last trial evaluated (the common case):
        // the frame holds x_prev + alpha*direction and its forces/energy, and
        // when every force-phase op is trial-invariant the driver may skip
        // re-evaluating it. Otherwise write the accepted geometry; the normal
        // force phase evaluates it (and stages any electronic history for the
        // enclosing physical-step transaction).
        const bool reuse = ctx.runtime.opt.trial_forces_reusable && last_valid
                           && alpha == last_alpha;
        if (reuse) {
            ctx.runtime.opt.forces_current = true;
        } else {
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
            for (int i = 0; i < n; ++i) {
                if (fixed && fixed[i])
                    continue;
                sp_x[i] = xp[i * 3 + 0] + alpha * direction_[i * 3 + 0];
                sp_y[i] = xp[i * 3 + 1] + alpha * direction_[i * 3 + 1];
                sp_z[i] = xp[i * 3 + 2] + alpha * direction_[i * 3 + 2];
            }
        }
        ATV_DEBUG("[lbfgs] line_search step={} mode={} alpha={:.6e} ok={} "
                  "n_eval={} reuse={}",
                  step_, static_cast<int>(ls_mode_), alpha, lr.ok,
                  lr.n_value_evals, reuse);
        return;
    }

    // ── Search-direction phase ───────────────────────────────────────

    // Gradient = -force (we minimize energy, force = -grad E).
    auto& x = x_ws_;
    auto& g = g_ws_;
#pragma omp parallel for schedule(static) if (n >= kParallelMinElements)
    for (int i = 0; i < n; ++i) {
        x[i * 3 + 0] = sp_x[i];
        x[i * 3 + 1] = sp_y[i];
        x[i * 3 + 2] = sp_z[i];
        if (fixed && fixed[i]) {
            reactions_[3 * i] = sp_fx[i];
            reactions_[3 * i + 1] = sp_fy[i];
            reactions_[3 * i + 2] = sp_fz[i];
            g[3 * i] = g[3 * i + 1] = g[3 * i + 2] = 0;
            continue;
        }
        g[i * 3 + 0] = -sp_fx[i];
        g[i * 3 + 1] = -sp_fy[i];
        g[i * 3 + 2] = -sp_fz[i];
    }

    ATV_DEBUG("[lbfgs] search_direction step={} stored_history={}", step_,
              hist_->stored());

    // Fold the step just taken into the curvature history, then recover the
    // quasi-Newton direction from it. Both the (s,y) update and Nocedal's two-loop
    // recursion now live in LbfgsHistory (cpu/minimizer/lbfgs_history.h) — they were
    // inlined here, reading ctx.frame directly, until the band optimizer became their
    // second caller and the algorithm had to stop being about atoms.
    hist_->push(x.data(), g.data(), dim);
    hist_->direction(g.data(), direction_.data(), dim);

    // Save the pre-step state for the next history update. It doubles as the line
    // search's base point: the trial geometry is x_prev + alpha*direction.
    hist_->save(x.data(), g.data(), dim);
    x_prev_valid_ = true;

    // Descent precheck (N&W §3.1 / Alg PR+): the quasi-Newton direction is a
    // descent direction iff g.p < 0. A bad (s,y) history or numerical noise
    // can violate it; reset to steepest descent so the line search is
    // well-posed. The dot products are globally reduced for rank-uniformity.
    double gd0 = global_sum(ctx, dot_local(g.data(), direction_.data(), dim));
    // With no stored pair the recursion returns -g scaled: already steepest.
    steepest_ = hist_->stored() == 0;
    // Max|direction| component for the line-search displacement cap.
    double dir_max = 0;
    if (!(gd0 < 0)) {
        steepest_ = true;
        double gg = 0;
        steepest_descent_(dim, gg, dir_max);
        gd0 = -global_sum(ctx, gg);
        ATV_DEBUG("[lbfgs] non-descent direction step={} — reset to -g", step_);
    } else {
        dir_max = max_abs_local(direction_.data(), dim);
    }
    ls_dir_max_ = global_max(ctx, dir_max);
    if (fixed)
        origin_stress_ = f.meta.get(kStress);
    ls_gd0_ = gd0;
    ls_phi0_ =
        f.meta.get(kEnergy); // energy at x_prev_ (pre-step, this geometry)

    ++step_;
}

} // namespace minimizer
} // namespace cpu
} // namespace ATV
