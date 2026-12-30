/// @file cpu/minimize/minimize.h
/// @brief cpu::minimizer::Minimize — concrete energy-minimizer driver.
///
/// `Minimize` is the user-facing CPU geometry-optimization preset — a
/// `Driver<minimizer::Phase>` which selects a stress or force criterion in `install_defaults()`.
/// It iterates an optimizer component (LBFGS / CG / FIRE / SteepestDescent), which publishes
/// force/displacement/energy metrics onto `ConvergenceMetrics`, until a criterion
/// judges them converged or `max_iter` is reached.
///
/// The setters set_evaluator, set_neighbor, set_observer, set_record and set_thermo come from
/// Driver; `Minimize` adds set_optimizer. `on(phase).add()` binds any other component.
///
/// **MPI / domain decomposition.** Halo / exchange / reverse live on
/// `ctx.md.comm` (`Runtime::step_linear_` / `run_slot_` wrap the force
/// slot). The Plan still mounts `md::mpi::Reduce` so Frame metadata is
/// global before `convergence_check`:
///
/// @code
///   force @ -1000  ZeroForces        (ctor)
///   force @  -999  ZeroEnergy        (ctor)
///   force @   -10  NeighborList      (set_neighbor)
///   force @     0  pair / bonded evaluators
///   force @   +20  md::mpi::Reduce   (install_defaults; makes
///                                     Frame metadata global *before* the
///                                     convergence_check phase reads them)
/// @endcode
///
/// The optimizer components are themselves DD-aware (owned-row loops,
/// globally-reduced inner products and convergence metrics — see
/// `lbfgs.h`). The recorders are DD-correct: `TrajectoryWriter` /
/// `FinalGeometry` gather the owner rows to rank 0
/// (`md::mpi::gather_to_root`, tag-ordered) before writing, and
/// `OptLog` reduces its metrics across ranks; all three write on
/// rank 0 only.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/reduce.h"
#include "atomiverse/cpu/component/bias.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/component/path_coupling.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/internal/search_axes.h"
#include "atomiverse/cpu/minimize/anisotropic_cell_relax.h"
#include "atomiverse/cpu/minimize/triclinic_cell_relax.h"
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/frame/internal/search_frame.h"
#endif

namespace ATV::cpu::minimizer
{

/// @brief Energy-minimization driver — convergence-aware Optimize loop.
///
/// Auto-adds ZeroForces and ZeroEnergy at force phase. Asynchronous
/// consumers (`cpu::AsyncConsumer`) read their iterations from
/// the driver's shared capture buffer. `install_defaults()` injects the MPI infrastructure
/// documented in the file header (single-rank: structural no-ops).
///
/// `validate_components()` requires ≥ 1 `Optimizer` component (e.g. `LBFGS`,
/// `CG`) and ≥ 1 plugin that `provides_energy()` or `provides_force()`
/// (e.g. `SCF`).
///
/// Inheritance: Minimize → Driver<minimizer::Phase> →
/// Driver<minimizer::Phase, cpu::device_tag>. Component stress targets require
/// matching stress convergence. Other optimizers default to force convergence.
/// Driver provides the shared categorical setters and slot variables.
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver that is bound to a Runtime has to throw.
class Minimize : public Driver<ATV::minimizer::Phase>
{
  public:
    /// @brief Completed run plus the still-live owner decomposition.
    struct DetachedRun
    {
        BigInt iterations = 0;
        std::unique_ptr<cpu::md::mpi::DomainDecomposition> decomposition;
    };

    /// @brief Iterate to convergence, or up to `max_iter` iterations.
    ///
    /// Each `run()` is a complete optimization, unlike MD: `setup_pass` re-runs the component
    /// `build()`, which clears the optimizer's curvature history, and `teardown_pass` runs before
    /// returning.
    ///
    /// @param frame Host-resident system state, updated in place.
    /// @param max_iter Iteration budget.
    /// @return Number of iterations actually executed (≤ `max_iter`).
    BigInt run(cpu::Frame& frame, BigInt max_iter) { return run_impl_(frame, max_iter, false).iterations; }

    /// @brief Optimize and transfer the final owner decomposition.
    ///
    /// Task orchestration uses this entry point to gather the final distributed
    /// Frame after component destruction. The decomposition is detached before
    /// Runtime shutdown, so its Cartesian communicator remains valid for gather.
    DetachedRun run_detached(cpu::Frame& frame, BigInt max_iter) { return run_impl_(frame, max_iter, true); }

    /// @brief User-facing entry — optimize the system stored in a molpy.Frame.
    /// For single-rank fixed-cell CG, LBFGS, FIRE and SteepestDescent,
    /// supply unique atoms.tag and a fixed_axes block of scalar int32 tag,
    /// fixed_x, fixed_y and fixed_z. A 1 freezes that component in addition
    /// to atoms.fixed. A 0 adds no lock. Match Frame and run units and
    /// use orthorhombic wrapping for partial locks. The Frame retains
    /// physical forces while convergence uses free components only.
    /// @param frame molpy.Frame handle (input geometry + output sink).
    /// @param max_iter Iteration budget.
    /// @return Number of iterations actually executed (≤ `max_iter`).
#ifdef ATV_HAS_MOLPY
    BigInt run(molrs::FrameRef& frame, BigInt max_iter)
    {
        cpu::Frame work = cpu::internal::import_search_frame(frame, std::move(import_index_), this->units().name());
        const BigInt iters = run(work, max_iter);
        cpu::to_molpy(work, frame);
        import_index_ = std::move(work.meta.get(kTagIndex));
        return iters;
    }
#endif

    Minimize()
    {
        // Phase-agnostic backend-root Zero*, bound to minimizer phases.
        // kStress is accumulated by the pair/bonded virials exactly like the
        // forces are (`PairLJCut` does `+=`), so it needs the same per-iteration
        // clean slate — without it a cell relax sums the virial over every
        // minimizer iteration and reports a pressure that only grows.
        this->on(ATV::minimizer::Phase::force)
            .add(cpu::ZeroForces{}, -1000)
            .add(cpu::ZeroEnergy{}, -999)
            .add(cpu::ZeroStress{}, -998);
    }

    // ─── Minimizer-specific categorical setters ─────────────────────
    //
    // set_evaluator, set_evaluator, set_angle, set_dihedral, set_neighbor,
    // set_observer, set_record, set_thermo are inherited from Driver.

    /// @brief Configure the optimization algorithm.
    template <typename O>
        requires(!std::is_lvalue_reference_v<O>)
    void set_optimizer(O&& o)
    {
        this->set_singular_default_owned_(std::forward<O>(o), optimizer_set_, "set_optimizer");
        invalidate_defaults_();
    }

    template <typename O>
    void set_optimizer_ref(O& o)
    {
        this->set_singular_default_ref_(o, optimizer_set_, "set_optimizer_ref");
        invalidate_defaults_();
    }

    template <typename O>
    void set_optimizer(O&) = delete;

  protected:
    void validate_components() const override
    {
        this->require_optimizer();
        this->require_energy_or_force();
    }

    void install_defaults() override
    {
        invalidate_defaults_();
        // The optimizer owns the objective. Pass it to criteria only when polling this loop.
        this->for_each_pending([&](const cpu::Component& c) {
            if (const auto* tri = dynamic_cast<const TriclinicCellRelax*>(&c))
                stress_target_ = &tri->target();
            if (const auto* ortho = dynamic_cast<const AnisotropicCellRelax*>(&c);
                ortho && ortho->has_component_target())
                stress_target_ = &ortho->target();
        });
        bool has_stress = false;
        for (auto* criterion : this->criteria_)
        {
            if (const auto* stress = dynamic_cast<const StressConverged*>(criterion))
            {
                if (stress_target_)
                    stress->validate_target(*stress_target_);
                has_stress = true;
            }
        }
        if (stress_target_ && !has_stress)
        {
            default_criterion_ = std::make_unique<StressConverged>();
        }
        else if (!this->has_convergence_criterion())
        {
            default_criterion_ = std::make_unique<ForceConverged>();
        }
        if (default_criterion_)
            this->add_criterion_ref(*default_criterion_);

        const auto s = this->scan_pending_infra_();

        // Global scalar reduction, explicitly bound to the force phase
        // (Reduce's default_bindings() are md::Phase values). Single-rank
        // no-op. Sits before convergence_check so the optimizer reads
        // globally-summed energy. Guarded: install_defaults() runs on every
        // build() and pending_ survives it, so an unguarded add mounts a
        // second Reduce on re-build — the duplicate re-allreduces already-
        // global scalars and multiplies the reported energy by the rank
        // count. Halo / exchange / reverse live on `ctx.md.comm`.
        if (!this->pending_named_("reduce"))
            this->on(ATV::minimizer::Phase::force).add(md::mpi::Reduce{}, +20);

        this->throw_if_missing_neighbor_list_(s, "Minimize",
                                              "Add `opt.set_neighbor(cpu::NeighborList<>{cutoff, skin})`.");
        // CG / L-BFGS keep row-indexed histories (x_prev, g_prev, s/y pairs),
        // so a sort at a rebuild or a line-search replay would silently
        // scramble the search direction. Drop sorting for this provider's life,
        // as MC does for its row transactions.
        this->for_each_pending_mut([](cpu::Component& c) {
            if (cpu::NeighborProvider* np = c.neighbor_provider())
                np->forbid_row_reordering();
        });
    }

    void clear_singular_on_unfix_(std::string_view name) override
    {
        if (optimizer_set_ && *optimizer_set_ == name)
            optimizer_set_.reset();

        // unfix recompiles the plan immediately, even before the first build.
        // Resolve inherited targets and restore required criteria before that rebind.
        install_defaults();
    }

  private:
    // A same-name replacement rebinds the plan without running install_defaults.
    // Force a rebuild and retire only the criterion lent by this preset.
    void invalidate_defaults_()
    {
        this->plan_ = {};
        stress_target_ = nullptr;
        if (default_criterion_)
        {
            this->release_mounted_(default_criterion_.get());
            default_criterion_.reset();
        }
    }

    DetachedRun run_impl_(cpu::Frame& frame, BigInt max_iter, bool detach_dd)
    {
        if (max_iter < 0)
            throw std::invalid_argument("Minimize iteration budget must be nonnegative");
        // Neighbor rebuilds wrap owned rows before force evaluation. Reject
        // anchors that would change coordinates or image at that boundary.
        if ((frame.has("atoms", "fixed") || frame.blocks.contains("fixed_axes")) &&
            this->scan_pending_infra_().has_neighbor_list)
        {
            cpu::internal::SearchAxes mask;
            mask.build(frame, false);
            mask.require_independent_wrapping(frame);
            const auto* fixed = mask.data();
            const auto changed = [](StorageReal before, StorageReal after) {
                using Bits = std::array<std::byte, sizeof(StorageReal)>;
                return std::bit_cast<Bits>(before) != std::bit_cast<Bits>(after);
            };
            const auto x = frame.span(kAtom_x);
            const auto y = frame.span(kAtom_y);
            const auto z = frame.span(kAtom_z);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                if (!fixed[i])
                    continue;
                double a = x[i];
                double b = y[i];
                double c = z[i];
                frame.box.wrap_into(a, b, c, nullptr);
                if (((fixed[i] & 1) && changed(x[i], a)) || ((fixed[i] & 2) && changed(y[i], b)) ||
                    ((fixed[i] & 4) && changed(z[i], c)))
                {
                    throw std::invalid_argument("Neighbor rebuild would move atoms.fixed or fixed_axes. Supply "
                                                "anchors invariant under box wrapping.");
                }
            }
        }
        setup_pass(frame);
        this->backend_->prepare_run();
        // Publish the re-entrant force re-eval handle so an Optimizer component can
        // evaluate trial geometries during the line_search phase. Replays the force
        // phase (zeroing → evaluator → reduce) on the frame's current geometry.
        // Captures `this`; valid for the run.
        this->backend_->context().opt.reeval_forces = [this](bool /*need_grad*/) {
            this->backend_->run_stage(Traits::eval_phase, /*step_idx=*/0);
        };
        // The initial state is written as step 0; iteration s then ends at
        // completed iteration s + 1.
        this->backend_->setup_output(0);
        auto& md_ctx = this->backend_->context().md;
        BigInt iters = 0;
        bool stopped = false;
        for (BigInt s = 0; s < max_iter; ++s)
        {
            mutable_outer_status().reset();
            // The budget's last iteration is the last step of the run: thermo
            // prints it whatever the cadence.
            md_ctx.is_last_step = (s == max_iter - 1);
            step_once(s);
            ++iters;
            // The optimizer publishes metrics; criteria alone judge convergence.
            if (poll_criteria_(s) != Verdict::Continue)
            {
                stopped = true;
                break;
            }
        }
        md_ctx.is_last_step = false;
        // A stop before the iteration budget forces output of the final state
        // (dumps and thermo, each unless that step is already written).
        if (stopped)
            this->backend_->final_output(iters);

        DetachedRun result;
        result.iterations = iters;
        if (detach_dd)
        {
            result.decomposition = teardown_pass_releasing_dd();
        }
        else
        {
            teardown_pass();
        }
        return result;
    }

#ifdef ATV_HAS_MOLPY
    cpu::TagIndex import_index_;
#endif
    std::optional<std::string> optimizer_set_;
    std::unique_ptr<cpu::Criterion> default_criterion_;
};

} // namespace ATV::cpu::minimizer
