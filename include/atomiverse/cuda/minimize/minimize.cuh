/// @file cuda/minimize/minimize.cuh
/// @brief cuda::minimizer::Minimize — the CUDA energy-minimizer preset.
///
/// `Minimize` is the single user-facing CUDA minimizer: a
/// `cuda::Driver<minimizer::Phase>` that owns a `run(frame, max_iter)` loop and a
/// build-time `validate_components()` contract (≥ 1 `Optimizer` and ≥ 1
/// plugin that `provides_energy()` or `provides_force()`).
///
/// There is no `cuda::OptimizeDriver` category above it any more. "Stop when converged"
/// is not a *kind of driver*, it is a **policy**: `install_defaults()` attaches a
/// `cuda::ForceConverged` handler when the user attached none, and the user can replace
/// it — tighten the tolerances, add a NaN guard, compose both — without touching a
/// driver class or an optimizer:
///
/// @code{.cpp}
///   cuda::minimizer::Minimize min;
///   min.set_optimizer(cuda::minimizer::LBFGS{});
///   min.add_criterion(cuda::ForceConverged{/*ftol=*/1e-3});   // replaces the default
///   min.add_criterion(cuda::StopOnNaN{});                     // …and composes with it
/// @endcode
///
/// Algorithms are hot-swappable components, not driver subclasses:
/// `cuda::minimizer::SteepestDescent`, `cuda::minimizer::CG` and
/// `cuda::minimizer::LBFGS` are Optimizer components plugged in via `add()`. Each of
/// them **measures and publishes** into `ctx.runtime.loop.metrics` (via the shared
/// `cuda::minimizer::ConvCheck`) and **decides nothing** — the handler decides. This
/// mirrors `cpu::minimizer::Minimize` exactly.
///
/// The constructor adds only infrastructure components. The phase-agnostic `Zero*`
/// initializers (`cuda/md/init.cuh`) are bound explicitly to `minimizer::Phase`.
///
/// @see cuda::Driver for the loop primitives + the handler slot
/// @see cuda/driver/criterion.cuh for ForceConverged / StopOnNaN
/// @see cuda::minimizer::SteepestDescent / CG / LBFGS for the Optimizer components
/// @see minimizer::Phase for the minimizer phase sequence
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/cell_relax.cuh"

namespace ATV {
namespace cuda {
namespace minimizer {

/// @brief CUDA energy-minimization preset.
///
/// Binds the phase-agnostic `Zero*` infrastructure components to
/// `minimizer::Phase::force`:
/// - ZeroForces at force phase (order -1000) — zeros fx, fy, fz.
/// - ZeroEnergy at force phase (order -999) — zeros potential energy.
/// - ZeroStress at force phase (order -998) — zeros the virial tensor.
///
/// Usage:
/// @code{.cpp}
/// cuda::minimizer::Minimize min;
/// min.set_optimizer(cuda::minimizer::SteepestDescent{0.01});
/// min.set_neighbor(cuda::NeighborList{3.0});
/// min.set_evaluator(cuda::PairLJCut{1.0, 1.0, 3.0});
/// min.build();          // install_defaults() → validate_components() → compile Plan
/// BigInt iters = min.run(frame, 500);
/// bool ok = min.converged();          // the LOOP knows — not the optimizer
/// @endcode
///
/// Inheritance: Minimize → cuda::Driver<minimizer::Phase> →
/// Driver<minimizer::Phase, cuda::device_tag>.
class Minimize : public cuda::Driver<ATV::minimizer::Phase> {
  public:
    /// @brief Construct the minimizer, binding the phase-agnostic `Zero*`
    ///        infrastructure components to `minimizer::Phase::force`.
    Minimize() {
        on(ATV::minimizer::Phase::force).add(ZeroForces{}, -1000);
        on(ATV::minimizer::Phase::force).add(ZeroEnergy{}, -999);
        on(ATV::minimizer::Phase::force).add(ZeroStress{}, -998);
    }

    /// @brief Iterate to convergence, or up to `max_iter` iterations.
    ///
    /// The Optimizer PUBLISHED its metrics during the step; the handlers judge them
    /// here. Neither `CG` nor `LBFGS` decides its own convergence any more — which is
    /// why a nested optimizer can no longer stop this loop.
    ///
    /// @param frame Host-resident system state; transferred H2D, minimized
    ///        on the device, retrieved D2H, updated in place.
    /// @param max_iter Iteration budget [dimensionless iteration count].
    /// @return Completed iterations through the first stop or budget. Cell
    /// relaxation freezes the terminal geometry on device and schedules
    /// force and output phases through the budget. Use deterministic forces.
    BigInt run(cpu::Frame& frame, BigInt max_iter) {
        if (max_iter < 0)
            throw std::invalid_argument(
                "Minimize iteration budget must be nonnegative");
        auto* cell = cell_run_(frame);
        const auto mobile =
            cpu::minimizer::internal::mobile_count(frame, false);
        // Keep the immutable mask alive through graph destruction, including
        // partial teardown on failure. No mask storage for unselected runs.
        std::unique_ptr<int, decltype(&cudaFree)> mask(nullptr, cudaFree);
        try {
            setup_pass(frame);
            auto& opt = this->backend_->context().opt;
            if (mobile && *mobile != frame.nlocal()) {
                const auto bytes = frame.nlocal() * sizeof(int);
                int* device = nullptr;
                ATV_CUDA_CHECK(device_malloc(&device, bytes));
                mask.reset(device);
                ATV_CUDA_CHECK(cudaMemcpy(
                    device, frame.span(ATV::minimizer::kAtomFixed).data(),
                    bytes, cudaMemcpyHostToDevice));
            }
            opt.fixed = mask.get();
            opt.mobile = mobile.value_or(frame.nlocal());
            this->backend_->prepare_run();
            // Enqueue only: the caller (the L-BFGS line search) judges the
            // trial on the device, the force fault included.
            this->backend_->context().opt.reeval_forces = [this](bool) {
                const int phase = slot_of(ATV::minimizer::Phase::force);
                this->backend_->execute_phases(0, phase, phase + 1);
            };
            // LAMMPS src/min.cpp Min::setup → Output::setup, e8c4c278a8
            // (Copyright (2003) Sandia Corporation, GPL-2.0-only): the
            // initial state is written as step 0; iteration s ends at
            // completed iteration s + 1 (`++update->ntimestep`). The
            // budget's last iteration is `update->laststep`: thermo prints
            // it whatever the cadence (`samples_final_step`).
            this->backend_->setup_output(0);
            this->backend_->set_report_step(max_iter - 1);
            if (cell) {
                // Replay the same force phases at a frozen terminal geometry.
                // The device owns the first stop count until retrieval.
                for (BigInt s = 0; s < max_iter; ++s)
                    step_once(s);
                this->backend_->set_report_step(-1);
                teardown_pass(frame);
                metrics_ = cell->metrics;
                if (status_.stop_requested)
                    return cell->steps;
                status_.stop_requested = cell->verdict == Verdict::Stop;
                status_.converged = cell->verdict == Verdict::Converged;
                if (status_.stop_requested)
                    status_.reason = cell->guard->name();
                else if (status_.converged)
                    for (auto* criterion : criteria_)
                        if (criterion->contributes_to_convergence()) {
                            status_.reason = criterion->name();
                            break;
                        }
                return cell->steps;
            }
            BigInt iters = 0;
            bool stopped = false;
            for (BigInt s = 0; s < max_iter; ++s) {
                this->mutable_outer_status().reset();
                step_once(s);
                ++iters;
                if (this->poll_criteria_(s) != Verdict::Continue) {
                    stopped = true;
                    break;
                }
            }
            this->backend_->set_report_step(-1);
            // LAMMPS Min::run: a stop before MAXITER forces output of the
            // final state (dumps and thermo, each unless already written).
            // The verdict is host-side already; this enqueues device work
            // and reads nothing back.
            if (stopped)
                this->backend_->final_output(iters);
            teardown_pass(frame);
            return iters;
        } catch (...) {
            // The backend ledger owns partial builds and reverse destruction.
            if (this->backend_) {
                try {
                    this->backend_->shutdown();
                } catch (...) {
                }
            }
            this->built_plugins_.clear();
            throw;
        }
    }

    /// set_evaluator / set_neighbor / set_observer / set_record come from
    /// cuda::Driver.

    /// @brief Configure the optimization algorithm (LAMMPS `min_style`).
    template <typename O,
              std::enable_if_t<!std::is_lvalue_reference_v<O>, int> = 0>
    Minimize& set_optimizer(O&& o) {
        const std::string n = o.name();
        this->mount_singular_(optimizer_set_, n, "set_optimizer", nullptr,
                              [&] { this->bind_defaults(std::forward<O>(o)); });
        return *this;
    }
    template <typename O>
    Minimize& set_optimizer_ref(O& o) {
        this->mount_singular_(optimizer_set_, o.name(), "set_optimizer", &o,
                              [&] { this->bind_defaults_ref(o); });
        return *this;
    }
    template <typename O>
    Minimize& set_optimizer(O&) = delete;

  protected:
    /// @brief Optimizer + energy or force plugin.
    void validate_components() const override {
        this->require_optimizer();
        this->require_energy_or_force();
    }

    /// @brief Attach the default termination policy, if the user attached none.
    ///
    /// A Minimize with no handler would never stop early — the optimizer publishes
    /// metrics and nobody judges them. So the PRESET supplies the policy it is a preset
    /// for. It contributes a default, not a semantics: textbook LAMMPS/ASE-ish
    /// tolerances, overridden wholesale with
    /// `min.add_criterion(cuda::ForceConverged{ftol, …})` before `build()`. Same rule and
    /// same defaults as `cpu::minimizer::Minimize`.
    void install_defaults() override {
        if (!this->has_convergence_criterion())
            this->add_criterion(cuda::ForceConverged{});
        const auto s = this->scan_pending_infra_();
        this->throw_if_missing_neighbor_list_(
            s, "cuda::minimizer::Minimize",
            "Add `min.set_neighbor(cuda::NeighborList{cutoff})`.");
    }

    void clear_singular_on_unfix_(std::string_view name_or_id) override {
        if (optimizer_set_ && *optimizer_set_ == name_or_id)
            optimizer_set_.reset();
    }

  private:
    internal::CellRun* cell_run_(const cpu::Frame& frame) {
        internal::CellRun* cell = nullptr;
        for_each_pending_mut([&](Component& c) {
            if (auto* iso = dynamic_cast<IsotropicCellRelax*>(&c))
                cell = &iso->run_;
            if (auto* aniso = dynamic_cast<AnisotropicCellRelax*>(&c))
                cell = &aniso->run_;
            if (auto* joint = dynamic_cast<JointIsotropicRelax*>(&c))
                cell = &joint->run_;
        });
        if (!cell) {
            for (auto* criterion : criteria_)
                if (dynamic_cast<PressureConverged*>(criterion)
                    || dynamic_cast<StressConverged*>(criterion))
                    throw std::invalid_argument(
                        "Cell criteria require a cell optimizer");
            return nullptr;
        }
        cpu::minimizer::internal::require_unconstrained_cell(frame);
        if (!(frame.box.volume() > 0) || !std::isfinite(frame.box.volume()))
            throw std::invalid_argument(
                "Cell relaxation requires positive finite volume");
        using Rule = internal::CellRule;
        const auto unit =
            units::for_frame(this->units_, frame).ev_per_cubic_angstrom();
        cell->rules.clear();
        cell->guard = nullptr;
        for (auto* criterion : criteria_) {
            if (auto* p = dynamic_cast<PressureConverged*>(criterion))
                cell->rules.push_back(
                    {Rule::pressure, p->target_,
                     units::resolve_style_default(p->tolerance_, 1e-5 * unit)});
            else if (auto* s = dynamic_cast<StressConverged*>(criterion))
                cell->rules.push_back(
                    {Rule::stress,
                     s->target_,
                     units::resolve_style_default(s->tolerance_, 1e-4 * unit),
                     {s->axes_[0], s->axes_[1], s->axes_[2]}});
            else if (auto* f = dynamic_cast<ForceConverged*>(criterion))
                cell->rules.push_back({Rule::force,
                                       0,
                                       0,
                                       {},
                                       f->ftol_,
                                       f->rms_ftol_,
                                       f->max_dtol_,
                                       f->rms_dtol_,
                                       f->etol_});
            else if (auto* guard = dynamic_cast<StopOnNaN*>(criterion))
                cell->guard = guard;
            else
                throw std::invalid_argument(
                    "Cell relaxation requires device pressure, stress or force "
                    "criteria");
        }
        return cell;
    }
    std::optional<std::string> optimizer_set_;
};

} // namespace minimizer
} // namespace cuda
} // namespace ATV
