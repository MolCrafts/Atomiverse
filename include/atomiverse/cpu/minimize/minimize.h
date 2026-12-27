/// @file cpu/minimize/minimize.h
/// @brief cpu::minimizer::Minimize — concrete energy-minimizer driver.
///
/// `Minimize` is the user-facing CPU geometry-optimization preset — a
/// `Driver<minimizer::Phase>` which attaches `cpu::ForceConverged` as a build-time default in `install_defaults()`.
/// It iterates an optimizer component (LBFGS / CG / FIRE), which publishes
/// force/displacement/energy metrics onto `ConvergenceMetrics`, until a criterion
/// judges them converged or `max_iter` is reached.
///
/// Exposes the same LAMMPS-shaped categorical setter API as
/// `cpu::md::MD` (minus the time-evolution setters): set_evaluator,
/// set_evaluator, set_angle, set_dihedral, set_neighbor, set_optimizer,
/// set_observer, set_record, set_thermo — all except set_optimizer
/// are inherited from Driver.
///
/// `add()` and `on(phase).add()` from the underlying `Driver<>`
/// remain public for user-defined hooks.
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
#include <memory>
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
#include "atomiverse/cpu/component/plane_wave.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#endif

namespace ATV {
namespace cpu {
namespace minimizer {

/// @brief Energy-minimization driver — convergence-aware Optimize loop.
///
/// Auto-adds ZeroForces and ZeroEnergy at force phase. Asynchronous
/// observers (`cpu::minimizer::AsyncObserver`) read their iterations from
/// the driver's shared capture buffer. `install_defaults()` injects the MPI infrastructure
/// documented in the file header (single-rank: structural no-ops).
///
/// `validate_components()` requires ≥ 1 `Optimizer` component (e.g. `LBFGS`,
/// `CG`) and ≥ 1 plugin that `provides_energy()` or `provides_force()`
/// (e.g. `SCF`).
///
/// Inheritance: Minimize → Driver<minimizer::Phase> →
/// Driver<minimizer::Phase, cpu::device_tag>. There is no `OptimizeDriver` category in
/// between any more: "stop when converged" is a `ForceConverged` criterion this preset
/// attaches in `install_defaults()`, and the user can replace it without touching a
/// driver class or an optimizer.
/// Driver provides the shared categorical setters and slot variables.
class Minimize : public Driver<ATV::minimizer::Phase> {
  public:
    /// @brief Completed run plus the still-live owner decomposition.
    struct DetachedRun {
        BigInt iterations = 0;
        std::unique_ptr<cpu::md::mpi::DomainDecomposition> decomposition;
    };

    /// @brief Iterate to convergence, or up to `max_iter` iterations.
    ///
    /// Unlike MD (continuable: consecutive calls extend one trajectory), each `run()`
    /// here is a complete, self-contained optimization — `setup_pass` re-runs component
    /// `build()`, wiping the optimizer's curvature history, and `teardown_pass` runs
    /// before returning. That is deliberate: a converged geometry has no useful
    /// "continuation state", so re-running means re-optimizing (possibly after the caller
    /// perturbed the system) and stale L-BFGS history would be wrong to keep.
    ///
    /// @param frame Host-resident system state, updated in place.
    /// @param max_iter Iteration budget.
    /// @return Number of iterations actually executed (≤ `max_iter`).
    BigInt run(cpu::Frame& frame, BigInt max_iter) {
        return run_impl_(frame, max_iter, false).iterations;
    }

    /// @brief Optimize and transfer the final owner decomposition.
    ///
    /// Task orchestration uses this entry point to gather the final distributed
    /// Frame after component destruction. The decomposition is detached before
    /// Runtime shutdown, so its Cartesian communicator remains valid for gather.
    DetachedRun run_detached(cpu::Frame& frame, BigInt max_iter) {
        return run_impl_(frame, max_iter, true);
    }

    /// @brief User-facing entry — optimize the system stored in a molpy.Frame.
    /// @param frame molpy.Frame handle (input geometry + output sink).
    /// @param max_iter Iteration budget.
    /// @return Number of iterations actually executed (≤ `max_iter`).
#ifdef ATV_HAS_MOLPY
    BigInt run(molrs::FrameRef& frame, BigInt max_iter) {
        cpu::Frame work = cpu::internal::materialize(
            frame, cpu::internal::EmptyHost::reject, std::move(import_index_),
            this->units().name(), {}, cpu::internal::FixedAtoms::import_mask);
        const BigInt iters = run(work, max_iter);
        cpu::to_molpy(work, frame);
        import_index_ = std::move(work.meta.get(kTagIndex));
        return iters;
    }
#endif

    Minimize() {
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

    /// @brief Configure the optimization algorithm (LAMMPS `min_style`).
    template <typename O>
        requires(!std::is_lvalue_reference_v<O>)
    Minimize& set_optimizer(O&& o) {
        this->set_singular_default_owned_(std::forward<O>(o), optimizer_set_,
                                          "set_optimizer");
        return *this;
    }

    template <typename O>
    Minimize& set_optimizer_ref(O& o) {
        this->set_singular_default_ref_(o, optimizer_set_, "set_optimizer_ref");
        return *this;
    }

    template <typename O>
    Minimize& set_optimizer(O&) = delete;

  protected:
    void validate_components() const override {
        this->require_optimizer();
        this->require_energy_or_force();
    }

    void install_defaults() override {
        // A Minimize with only stop guards would never converge — the optimizer publishes
        // metrics and nobody judges them. So the PRESET supplies the policy it is a
        // preset for. This is what "MD-style pipelines become a default-constructed
        // driver + criterion" means in practice: the class contributes a default, not a
        // category.
        //
        // Textbook LAMMPS/ASE-ish defaults; override wholesale with
        // `opt.add_criterion(cpu::ForceConverged{ftol, ...})` before build().
        if (!this->has_convergence_criterion())
            this->add_criterion(cpu::ForceConverged{});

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

        this->throw_if_missing_neighbor_list_(
            s, "Minimize",
            "Add `opt.set_neighbor(cpu::md::NeighborList<>{cutoff, skin})`.");
        // LAMMPS carries its per-atom minimizer vectors through FixMinimize
        // when `atom_modify sort` fires inside Min::energy_force. CG / L-BFGS
        // here keep row-indexed histories (x_prev, g_prev, s/y pairs), so a
        // sort at a rebuild or a line-search replay would silently scramble
        // the search direction. Drop sorting for this provider's life, as MC
        // does for its row transactions.
        this->for_each_pending_mut([](cpu::Component& c) {
            if (cpu::NeighborProvider* np = c.neighbor_provider())
                np->forbid_row_reordering();
        });
    }

    void clear_singular_on_unfix_(std::string_view name) override {
        if (optimizer_set_ && *optimizer_set_ == name)
            optimizer_set_.reset();
    }

  private:
    DetachedRun run_impl_(cpu::Frame& frame, BigInt max_iter, bool detach_dd) {
        if (max_iter < 0)
            throw std::invalid_argument(
                "Minimize iteration budget must be nonnegative");
        // Neighbor rebuilds wrap owned rows before force evaluation. Reject
        // anchors that would change coordinates or image at that boundary.
        if (frame.has("atoms", "fixed")
            && this->scan_pending_infra_().has_neighbor_list) {
            internal::mobile_count(frame, false);
            const auto fixed = frame.span(internal::kAtomFixed);
            const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                       z = frame.span(kAtom_z);
            for (int i = 0; i < frame.nlocal(); ++i) {
                if (!fixed[i])
                    continue;
                double a = x[i], b = y[i], c = z[i];
                frame.box.wrap_into(a, b, c, nullptr);
                if (a != x[i] || b != y[i] || c != z[i])
                    throw std::invalid_argument(
                        "Neighbor rebuild would move atoms.fixed. Supply "
                        "anchors invariant under box wrapping.");
            }
        }
        setup_pass(frame);
        this->backend_->prepare_run();
        // Publish the re-entrant force re-eval handle so an Optimizer component can
        // evaluate trial geometries during the line_search phase. Replays the force
        // phase (zeroing → evaluator → reduce) on the frame's current geometry.
        // Captures `this`; valid for the run.
        this->backend_->context().opt.reeval_forces =
            [this](bool /*need_grad*/) {
                this->backend_->run_stage(Traits::eval_phase, /*step_idx=*/0);
            };
        // LAMMPS src/min.cpp Min::setup → Output::setup, e8c4c278a8
        // (Copyright (2003) Sandia Corporation, GPL-2.0-only): the initial
        // state is written as step 0; iteration s then ends at completed
        // iteration s + 1 (`ntimestep = ++update->ntimestep` in iterate()).
        this->backend_->setup_output(0);
        auto& md_ctx = this->backend_->context().md;
        BigInt iters = 0;
        bool stopped = false;
        for (BigInt s = 0; s < max_iter; ++s) {
            mutable_outer_status().reset();
            // The budget's last iteration is LAMMPS `update->laststep`:
            // thermo prints it whatever the cadence.
            md_ctx.is_last_step = (s == max_iter - 1);
            step_once(s);
            ++iters;
            // The optimizer publishes metrics; criteria alone judge convergence.
            if (poll_criteria_(s) != Verdict::Continue) {
                stopped = true;
                break;
            }
        }
        md_ctx.is_last_step = false;
        // LAMMPS Min::run: a stop before MAXITER forces output of the final
        // state (dumps and thermo, each unless that step is already written).
        if (stopped)
            this->backend_->final_output(iters);

        DetachedRun result;
        result.iterations = iters;
        if (detach_dd)
            result.decomposition = teardown_pass_releasing_dd();
        else
            teardown_pass();
        return result;
    }

#ifdef ATV_HAS_MOLPY
    cpu::TagIndex import_index_;
#endif
    std::optional<std::string> optimizer_set_;
};

} // namespace minimizer
} // namespace cpu
} // namespace ATV
