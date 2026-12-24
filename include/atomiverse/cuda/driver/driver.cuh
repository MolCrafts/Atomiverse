/// @file cuda/driver/driver.cuh
/// @brief cuda::Driver — a loop node: stages + plan + handlers. **Not a category.**
///
/// ## There is no category any more
///
/// There used to be three classes here — `cuda::EvaluateDriver`, `cuda::DynamicsDriver`,
/// `cuda::OptimizeDriver` — one per "task type", and they differed from one another by
/// an `if`. Evaluate ran one pass. Dynamics ran a budget. Optimize stopped when a
/// component had written `outer_status.converged`. Every new method demanded a fourth,
/// and no user could write a fifth, because "when do we stop" was a private `if` inside
/// a driver class.
///
/// Stripped to the bone, a Driver is only three things:
///
///   1. **Stages**      — a typed phase sequence (an enum); the Plan binds nodes to it.
///   2. **Iteration**   — walk the stages, repeatedly.
///   3. **Termination** — when to stop.
///
/// (3) was the one welded into the class hierarchy, and it is the only thing the three
/// classes disagreed about. Take it out and hand it to a policy object, and there is
/// nothing left for a category to be. So:
///
/// @code
///   Driver<PhaseEnum, DeviceTag>       ← plan / dispatch primitive (facade/driver.h)
///     ├─ cpu::Driver<PhaseEnum>     ← the CPU loop node
///     └─ cuda::Driver<PhaseEnum>   ← THE loop node             (this file)
///          └─ {cuda::Evaluate, cuda::md::MD, cuda::minimizer::Minimize}  ← presets
/// @endcode
///
/// Four levels became two. A **preset** is not an architectural layer: it is a class
/// whose *constructor* (or `install_defaults()`) attaches the default handler and
/// infrastructure that a given kind of run wants (`Minimize` attaches `ForceConverged`;
/// `MD` attaches none — a step budget IS its termination). It contributes defaults, not
/// semantics, and a user can override every one of them.
///
/// ## What this class provides
///
///   1. `build()` — installs infrastructure (`install_defaults()`), then validates the
///      component set, then compiles the Plan.
///   2. The loop primitives every preset composes its `run()` from: `setup_pass`,
///      `step_once`, `poll_criteria_`, `teardown_pass`. The CUDA flavour of
///      `setup_pass` materializes the host frame onto the device (H2D) and
///      `teardown_pass` retrieves it back (D2H).
///   3. **This loop's own** `IterationStatus` + `ConvergenceMetrics` — owned here, borrowed by
///      the Context (`cuda::LoopServices`). A nested loop cannot reach the loop above
///      it.
///   4. The termination policy slot: `add_criterion(…)`, plural, composed by severity —
///      **Stop > Converged > Continue**. @see cuda/driver/criterion.cuh
///
/// Categorical setters (`set_evaluator` / `set_neighbor` / `set_observer` /
/// `set_record`) live here, same as `cpu::Driver`. Presets add only
/// loop-specific slots (`set_integrator`, `set_optimizer`, `set_thermo`).
/// There is no MPI: the CUDA driver loop is single-rank, so
/// `poll_criteria_` reduces nothing. When a multi-GPU driver loop lands,
/// the reduction goes in `poll_criteria_` and no handler changes.
///
/// User code does not subclass this directly — it constructs a preset.
#pragma once
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomiverse/core/device.h"
#include "atomiverse/core/driver_template.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/curvature_protocol.cuh"
#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/long_range_protocol.cuh"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/driver/device_loop.cuh"

namespace ATV {
namespace cuda {

/// @brief Phase traits for each CUDA workflow's phase enum.
///
/// Maps PhaseEnum → eval phase (pair/bonded / electronic energy) and
/// neighbor phase. MD has a dedicated `neighbor` phase; Evaluate and
/// Minimize fold the neighbor list into `eval_phase` at order -10.
template <typename PhaseEnum>
struct PhaseTraits;

template <>
struct PhaseTraits<ATV::md::Phase> {
    static constexpr auto eval_phase = ATV::md::Phase::force;
    static constexpr auto neighbor_phase = ATV::md::Phase::neighbor;
    static constexpr auto end_phase = ATV::md::Phase::end_of_step;
};

template <>
struct PhaseTraits<ATV::minimizer::Phase> {
    static constexpr auto eval_phase = ATV::minimizer::Phase::force;
    static constexpr auto neighbor_phase = ATV::minimizer::Phase::force;
    static constexpr auto end_phase = ATV::minimizer::Phase::end_of_step;
};

template <>
struct PhaseTraits<ATV::evaluate::Phase> {
    static constexpr auto eval_phase = ATV::evaluate::Phase::evaluate;
    static constexpr auto neighbor_phase = ATV::evaluate::Phase::evaluate;
    static constexpr auto end_phase = ATV::evaluate::Phase::finalize;
};

/// SCF (`cuda::scf::RHF : Driver<scf::Phase>`): the loop is the method.
/// No neighbor list; end-of-iteration is `check`.
template <>
struct PhaseTraits<ATV::scf::Phase> {
    static constexpr auto eval_phase = ATV::scf::Phase::fock;
    static constexpr auto neighbor_phase = ATV::scf::Phase::fock;
    static constexpr auto end_phase = ATV::scf::Phase::check;
};

/// Plane-wave SCF uses potential, band, density, mix and check phases.
template <>
struct PhaseTraits<ATV::pw::Phase> {
    static constexpr auto eval_phase = ATV::pw::Phase::veff;
    static constexpr auto neighbor_phase = ATV::pw::Phase::veff;
    static constexpr auto end_phase = ATV::pw::Phase::check;
};

/// GPW builds the KS operator before mixing, orbitals and density updates.
template <>
struct PhaseTraits<ATV::gpw::Phase> {
    static constexpr auto eval_phase = ATV::gpw::Phase::ks_build;
    static constexpr auto neighbor_phase = ATV::gpw::Phase::ks_build;
    static constexpr auto end_phase = ATV::gpw::Phase::check;
};

/// NDDO methods use the rebuilt Fock before publishing residuals at check.
template <>
struct PhaseTraits<ATV::nddo::Phase> {
    static constexpr auto eval_phase = ATV::nddo::Phase::fock;
    static constexpr auto neighbor_phase = ATV::nddo::Phase::fock;
    static constexpr auto end_phase = ATV::nddo::Phase::check;
};

/// @brief CUDA-backend loop node — shared by every CUDA preset.
///
/// @tparam PhaseEnum Phase enum type for the workflow (must end with a `COUNT`
///         sentinel).
template <typename PhaseEnum>
class Driver : public ATV::Driver<PhaseEnum, cuda::device_tag> {
  public:
    using Base = ATV::Driver<PhaseEnum, cuda::device_tag>;
    using Traits = PhaseTraits<PhaseEnum>;

    /// @brief Install infrastructure, validate the component set, compile the Plan.
    ///
    /// Order matters: `install_defaults()` first (so auto-injected components — and the
    /// preset's default handler — are visible to validation and to the compiled Plan),
    /// `validate_components()` second (so a build with a missing required component
    /// throws before the Plan is compiled), `Base::build()` last.
    void build() {
        this->require_mutable_();
        install_defaults();
        validate_long_range_contract_();
        validate_components();
        negotiate_curvature_();
        Base::build();
        this->plan_.lifecycle_only.assign(criteria_.begin(), criteria_.end());
    }

    // ── Termination policy ─────────────────────────────────────────────────

    /// @brief Attach a termination policy. Plural — handlers compose.
    ///
    /// `min.add_criterion(cuda::ForceConverged{0.01});`
    /// `sim.add_criterion(cuda::StopOnNaN{});`
    ///
    /// This is the seam that used to be a class hierarchy.
    /// @see cuda/driver/criterion.cuh
    /// @param h A Criterion subclass, moved in.
    /// @return Reference to self, for chaining.
    template <typename H>
        requires(!std::is_lvalue_reference_v<H>)
    Driver& add_criterion(H&& h) {
        this->require_mutable_();
        using D = std::decay_t<H>;
        static_assert(std::is_base_of_v<cuda::Criterion, D>);
        auto owned = std::make_unique<D>(std::forward<H>(h));
        auto* raw = owned.get();
        if (!raw->default_bindings().empty())
            this->bind_defaults_ref(*raw);
        criteria_owned_.push_back(std::move(owned));
        criteria_.push_back(raw);
        return *this;
    }

    /// @brief Borrow a criterion; the caller retains ownership.
    template <typename C>
    Driver& add_criterion_ref(C& c) {
        this->require_mutable_();
        static_assert(std::is_base_of_v<cuda::Criterion, C>);
        if (!c.default_bindings().empty())
            this->bind_defaults_ref(c);
        criteria_.push_back(&c);
        return *this;
    }

    template <typename C>
    void add_criterion(C&) = delete;

    /// @brief Whether any handler is attached (a preset injects a default if not).
    bool has_criterion() const { return !criteria_.empty(); }

    /// @brief Whether a successful-convergence requirement is attached.
    bool has_convergence_criterion() const {
        return std::any_of(
            criteria_.begin(), criteria_.end(),
            [](const auto& h) { return h->contributes_to_convergence(); });
    }

    /// @brief Did this loop terminate because a handler declared success?
    ///
    /// **The loop knows; the algorithm does not.** `CG::converged()` and
    /// `LBFGS::converged()` are deleted: an optimizer that publishes metrics and does
    /// not judge them has no business claiming to know the verdict, and asking it was
    /// how the policy got welded to the algorithm in the first place.
    bool converged() const { return status_.converged; }

    /// @brief Which handler ended the loop (empty if it simply ran out of budget).
    const std::string& stop_reason() const { return status_.reason; }

    /// @brief Unmount one plugin by `name()` (LAMMPS `unfix`).
    ///
    /// Destroys the node if it has been built, drops it from the live table,
    /// recompiles the Plan, and re-runs `validate_components()`.
    /// Call between steps or `run()` chunks, not from `launch()`.
    /// @param name_or_id Exact `Component::name()`.
    /// @throws std::runtime_error if none / several match, if called during
    ///         launch, or if the remaining set fails `validate_components`.
    void unfix(std::string_view name_or_id) {
        this->unmount_(
            name_or_id, launching_,
            [&](cuda::Component* c) { release_mounted_(c); }, criteria_);
        clear_singular_on_unfix_(name_or_id);
        if (neighbor_set_ && *neighbor_set_ == name_or_id)
            neighbor_set_.reset();
        rebind_from_live_table_();
    }

    /// @brief Register an energy/force source at the driver's eval/force phase.
    template <typename E,
              std::enable_if_t<!std::is_lvalue_reference_v<E>, int> = 0>
    void set_evaluator(E&& e) {
        this->on(Traits::eval_phase).add(std::forward<E>(e), /*order=*/0);
    }
    template <typename E>
    void set_evaluator_ref(E& e) {
        this->on(Traits::eval_phase).add_ref(e, /*order=*/0);
    }
    template <typename E>
    void set_evaluator(E&) = delete;

    /// @brief Neighbor list at `neighbor_phase` @ -10.
    template <typename N,
              std::enable_if_t<!std::is_lvalue_reference_v<N>, int> = 0>
    void set_neighbor(N&& n_comp) {
        set_singular_at_owned_(std::forward<N>(n_comp), neighbor_set_,
                               "set_neighbor", Traits::neighbor_phase, -10);
    }
    template <typename N>
    void set_neighbor_ref(N& n_comp) {
        set_singular_at_ref_(n_comp, neighbor_set_, "set_neighbor_ref",
                             Traits::neighbor_phase, -10);
    }
    template <typename N>
    void set_neighbor(N&) = delete;

    /// @brief Derived-quantity observer (uses `default_bindings()`). Plural.
    template <typename Obs,
              std::enable_if_t<!std::is_lvalue_reference_v<Obs>, int> = 0>
    void set_observer(Obs&& obs) {
        this->bind_defaults(std::forward<Obs>(obs));
    }
    template <typename Obs>
    void set_observer_ref(Obs& obs) {
        this->bind_defaults_ref(obs);
    }
    template <typename Obs>
    void set_observer(Obs&) = delete;

    /// @brief Recorder / I/O sink (uses `default_bindings()`). Plural.
    template <typename R,
              std::enable_if_t<!std::is_lvalue_reference_v<R>, int> = 0>
    void set_record(R&& r) {
        this->bind_defaults(std::forward<R>(r));
    }
    template <typename R>
    void set_record_ref(R& r) {
        this->bind_defaults_ref(r);
    }
    template <typename R>
    void set_record(R&) = delete;

  protected:
    /// @brief Subclass hook — attach default handlers / auto-inject infrastructure
    ///        derived from declared user state (`cuda::minimizer::Minimize` attaches a
    ///        `ForceConverged` handler when the user attached none). Default no-op.
    ///        Called from `build()` before `validate_components()`, so anything it adds
    ///        counts toward validation.
    virtual void install_defaults() {}

    /// @brief Subclass hook — validate the component set and throw on
    ///        missing roles / capabilities.
    ///
    /// Called *before* the Plan is built, so `this->pending_` still
    /// carries the registered components.
    virtual void validate_components() const = 0;

    /// @brief Walk every pending component binding.
    ///
    /// Components with multiple `default_bindings()` entries appear once
    /// per binding — duplicate-tolerant predicates are expected.
    /// @tparam Fn Callable invoked as `fn(const cuda::Component&)`.
    /// @param fn Visitor applied to each pending component.
    template <typename Fn>
    void for_each_pending(Fn&& fn) const {
        for (const auto& pb : this->pending_)
            fn(*pb.component);
        for (auto* c : criteria_)
            fn(*c);
    }

    /// @brief Mutable variant of for_each_pending — visitor may mutate the
    /// component. @tparam Fn Callable `fn(cuda::Component&)`.
    template <typename Fn>
    void for_each_pending_mut(Fn&& fn) {
        for (auto& pb : this->pending_)
            fn(*pb.component);
        for (auto* c : criteria_)
            fn(*c);
    }

    // ── Driver loop helpers (protected — presets only) ──────────────

    /// @brief One-time setup — backend init, plan load, H2D materialize,
    ///        component build.
    ///
    /// The CUDA flavour transfers the host frame onto the device
    /// (`materialize`, H2D) before building components.
    /// @param frame Host-resident system state, transferred to the device.
    virtual bool uses_electronic_frame() const { return false; }
    virtual void prepare_clocks_(const units::UnitSystem&) {}
    /// @brief Publish the run's integration schedule (rRESPA) on the
    ///        Context before any component builds; mirrors the CPU hook.
    virtual void publish_schedule_(cuda::Context&) {}

    void setup_pass(cpu::Frame& frame) {
        if (!units::has_frame_units(frame))
            units::annotate(frame, uses_electronic_frame()
                                       ? "electronic"
                                       : this->units_.name());
        if (uses_electronic_frame()) {
            if (units::needs_conversion(frame, "electronic"))
                throw std::invalid_argument(
                    "electronic driver requires a prepared electronic Frame");
        } else
            units::require_frame_units(frame, this->units_.style);
        if (!this->backend_)
            this->backend_ = std::make_unique<typename Base::BackendT>();
        this->backend_->init();
        // LAMMPS `units`: one style for the run, on the Context before any
        // component builds.
        this->backend_->context().units =
            uses_electronic_frame() ? units::UnitSystem::electronic()
                                    : units::for_frame(this->units_, frame);
        this->units_bound_ = true;
        prepare_clocks_(this->backend_->context().units);
        this->backend_->capture().set_budget(this->capture_buffer_bytes_);
        this->backend_->load(this->plan_);
        this->backend_->materialize(frame);
        // Point the Context at THIS loop's status + metrics. The loop owns them; the
        // Context only borrows. A nested driver would re-point them at its own, which
        // is what makes a nested loop physically unable to stop its parent.
        this->backend_->context().loop.status = &status_;
        this->backend_->context().loop.metrics = &metrics_;
        publish_schedule_(this->backend_->context());
        this->backend_->build_components();
        mark_built_from_pending_();
        status_.reset();
        metrics_ = ConvergenceMetrics{};
    }

    /// @brief Acquire this method's stages on an existing parent execution owner.
    /// Repeated calls reuse built stages and acquire only newly mounted components.
    /// The borrowed Frame must be the parent's resident Frame in this implementation.
    void build_borrowed_(cuda::Context& ctx, cuda::Frame& frame) {
        auto* execution = ctx.exec.backend;
        if (!execution || &execution->context() != &ctx
            || &execution->frame() != &frame)
            throw std::invalid_argument("CUDA nested driver requires its "
                                        "parent Backend and device Frame");
        if (borrowed_backend_) {
            if (borrowed_backend_ != execution || borrowed_frame_ != &frame)
                throw std::logic_error(
                    "CUDA nested driver is bound to another parent");
            flush_new_mounts_();
            return;
        }
        this->adopt_parent_units_(
            ctx.exec.inherited_units ? *ctx.exec.inherited_units : ctx.units);
        this->build();
        borrowed_backend_ = execution;
        borrowed_frame_ = &frame;
        try {
            execution->build_plan(this->plan_);
            mark_built_from_pending_();
            this->mutation_lock_ = execution->mutation_lock();
        } catch (...) {
            borrowed_backend_ = nullptr;
            borrowed_frame_ = nullptr;
            built_plugins_.clear();
            throw;
        }
    }

    /// @brief Dispatch one child iteration without loading over the parent Plan.
    /// The method owns loop-status binding and convergence; this guard owns the
    /// mutation lock, and Backend owns requests, frequencies and stream dispatch.
    void step_borrowed_(cuda::Context& ctx, cuda::Frame& frame, BigInt step) {
        if (!borrowed_backend_ || ctx.exec.backend != borrowed_backend_
            || &borrowed_backend_->context() != &ctx
            || borrowed_frame_ != &frame)
            throw std::logic_error(
                "CUDA nested driver has no matching live parent");
        struct Guard {
            bool& flag;
            const bool*& lock;
            bool saved;
            const bool* saved_lock;
            ~Guard() {
                flag = saved;
                lock = saved_lock;
            }
        } guard{launching_, this->mutation_lock_, launching_,
                this->mutation_lock_};
        launching_ = true;
        this->mutation_lock_ = &launching_;
        borrowed_backend_->execute_phases(
            this->plan_, step, 0, static_cast<int>(this->plan_.slots.size()));
    }

    /// @brief Release mounted stages without freeing the parent's streams/Frame.
    /// Safe after an unsuccessful initial build; identity mismatch is rejected.
    void destroy_borrowed_(cuda::Context& ctx, cuda::Frame& frame) {
        if (!borrowed_backend_)
            return;
        if (ctx.exec.backend != borrowed_backend_
            || &borrowed_backend_->context() != &ctx
            || borrowed_frame_ != &frame)
            throw std::logic_error(
                "CUDA nested driver belongs to another parent");
        Plan<cuda::Component> acquired;
        for (auto* c : this->plan_.components())
            if (built_plugins_.count(c))
                acquired.lifecycle_only.push_back(c);
        struct Guard {
            Driver* self;
            ~Guard() {
                self->borrowed_backend_ = nullptr;
                self->borrowed_frame_ = nullptr;
                self->built_plugins_.clear();
                self->mutation_lock_ = nullptr;
            }
        } guard{this};
        borrowed_backend_->destroy_plan(acquired);
    }

    /// @brief Single iteration through the compiled Plan.
    /// @param iter_index Zero-based iteration index passed to components.
    void step_once(BigInt iter_index) {
        struct Guard {
            bool& flag;
            const bool*& lock;
            bool saved;
            const bool* saved_lock;
            ~Guard() {
                flag = saved;
                lock = saved_lock;
            }
        } guard{launching_, this->mutation_lock_, launching_,
                this->mutation_lock_};
        launching_ = true;
        this->mutation_lock_ = &launching_;
        this->backend_->step(iter_index);
    }

    /// @brief `Backend::resume_step` under the launch guard of `step_once`
    ///        (an MD step recovered from a capacity fault).
    void resume_once(BigInt iter_index) {
        struct Guard {
            bool& flag;
            const bool*& lock;
            bool saved;
            const bool* saved_lock;
            ~Guard() {
                flag = saved;
                lock = saved_lock;
            }
        } guard{launching_, this->mutation_lock_, launching_,
                this->mutation_lock_};
        launching_ = true;
        this->mutation_lock_ = &launching_;
        this->backend_->resume_step(iter_index);
    }

    /// @brief Tear down — destroy components, retrieve results (D2H),
    ///        shut down the backend.
    /// @param frame Host-resident frame populated from the device.
    /// @param copy_forces Retrieve force columns; false preserves host values.
    void teardown_pass(cpu::Frame& frame, bool copy_forces = true) {
        this->backend_->sync();
        this->backend_->destroy_components();
        this->backend_->retrieve(frame, copy_forces);
        this->backend_->shutdown();
        built_plugins_.clear();
    }

    /// @brief Ask every handler about the iteration just completed, and reduce.
    ///
    /// Composition: every declared convergence requirement must pass; Stop wins, so a
    /// run that has gone numerically insane cannot report success by also happening to
    /// satisfy a force tolerance.
    ///
    /// Also folds `status_.stop_requested`, which a *component* may set — components
    /// request stops, they never declare convergence: `IterationStatus::converged` is
    /// written here, from the handlers' reduced verdict, and nowhere else.
    ///
    /// Single-rank: unlike `cpu::Driver::poll_criteria_` there is no `MPI_Allreduce`
    /// of the severity, because the CUDA driver loop has no communicator.
    ///
    /// @param iteration Index of the iteration just completed.
    /// @return The reduced verdict.
    Verdict poll_criteria_(BigInt iteration) {
        return poll_criteria_(iteration, this->backend_->frame(),
                              this->backend_->context());
    }

    /// @brief Same composition as `poll_criteria_(int)`, on a borrowed
    ///        frame and context. Nested SCF uses the parent's device frame
    ///        instead of `this->backend_`.
    Verdict poll_criteria_(BigInt iteration, const cuda::Frame& frame,
                           const cuda::Context& ctx) {
        struct DispatchGuard {
            bool& launching;
            const bool*& lock;
            bool saved;
            const bool* saved_lock;
            ~DispatchGuard() {
                launching = saved;
                lock = saved_lock;
            }
        } guard{launching_, this->mutation_lock_, launching_,
                this->mutation_lock_};
        launching_ = true;
        this->mutation_lock_ = &launching_;
        const cuda::LoopState st{iteration, frame, ctx, metrics_};
        bool stop = status_.stop_requested;
        bool satisfied = has_convergence_criterion();
        bool invalid = false;
        std::string reason;
        for (auto& h : criteria_) {
            const Verdict hv = h->verdict(st);
            if (hv == Verdict::Stop) {
                if (!stop)
                    status_.reason = h->name();
                stop = true;
            }
            if (h->contributes_to_convergence()) {
                satisfied &= hv == Verdict::Converged;
                if (hv == Verdict::Converged && reason.empty())
                    reason = h->name();
            } else if (hv == Verdict::Converged) {
                invalid = true;
            }
        }
        if (invalid)
            throw std::logic_error(
                "Criterion returned Converged without declaring "
                "contributes_to_convergence()");
        status_.converged = !stop && satisfied;
        status_.stop_requested = stop;
        if (status_.converged)
            status_.reason = std::move(reason);
        return stop ? Verdict::Stop
                    : (satisfied ? Verdict::Converged : Verdict::Continue);
    }

    /// @brief Run up to @p budget iterations of this plan as a loop the
    ///        device decides (iron law 10), on a borrowed parent or this
    ///        driver's own backend.
    ///
    /// One iteration (every phase, then each criterion's
    /// `enqueue_verdict`) is captured once into a WHILE-node graph
    /// (`cuda::DeviceLoop`) and launched once; the device composes the
    /// verdicts exactly as `poll_criteria_` does and stops on the deciding
    /// iteration. The host then makes the loop's single sanctioned
    /// readback: the control word and each criterion's `enqueue_retrieve`
    /// copies, one synchronization, then `conclude` and the status.
    /// @param ctx Execution context the plan was built on.
    /// @param frame Device frame of that context.
    /// @param budget Iteration cap [count, >= 1].
    /// @return Completed iterations [count].
    /// @throws std::logic_error If a criterion cannot judge on the device,
    ///         or a guard returned Converged.
    BigInt run_device_loop_(cuda::Context& ctx, cuda::Frame& frame,
                            BigInt budget) {
        auto* execution =
            borrowed_backend_ ? borrowed_backend_ : this->backend_.get();
        if (!execution || &execution->context() != &ctx
            || &execution->frame() != &frame)
            throw std::logic_error(
                "CUDA device loop has no matching execution owner");
        if (budget < 1 || budget > std::numeric_limits<int>::max())
            throw std::invalid_argument(
                "CUDA device loop requires a budget in [1, INT_MAX]");
        if (criteria_.empty())
            throw std::logic_error(
                "CUDA device loop requires a termination criterion");
        std::vector<bool> contributes;
        std::vector<std::uintptr_t> key{
            reinterpret_cast<std::uintptr_t>(ctx.stream),
            reinterpret_cast<std::uintptr_t>(&frame),
            reinterpret_cast<std::uintptr_t>(frame.atoms.x),
            reinterpret_cast<std::uintptr_t>(frame.atoms.y),
            reinterpret_cast<std::uintptr_t>(frame.atoms.z),
            reinterpret_cast<std::uintptr_t>(frame.box),
            reinterpret_cast<std::uintptr_t>(frame.scalars),
            reinterpret_cast<std::uintptr_t>(frame.force_fault),
            reinterpret_cast<std::uintptr_t>(&this->plan_)};
        for (auto* c : this->plan_.components()) {
            key.push_back(reinterpret_cast<std::uintptr_t>(c));
            key.push_back(static_cast<std::uintptr_t>(c->graph_epoch()));
        }
        for (auto* c : criteria_) {
            if (!c->judges_on_device())
                throw std::logic_error("criterion '" + c->name()
                                       + "' cannot judge a device-decided "
                                         "loop");
            contributes.push_back(c->contributes_to_convergence());
            key.push_back(reinterpret_cast<std::uintptr_t>(c));
            key.push_back(static_cast<std::uintptr_t>(c->graph_epoch()));
        }
        struct Guard {
            bool& flag;
            const bool*& lock;
            bool saved;
            const bool* saved_lock;
            ~Guard() {
                flag = saved;
                lock = saved_lock;
            }
        } guard{launching_, this->mutation_lock_, launching_,
                this->mutation_lock_};
        launching_ = true;
        this->mutation_lock_ = &launching_;
        const auto stream = static_cast<cudaStream_t>(ctx.stream);
        const int end = static_cast<int>(this->plan_.slots.size());
        device_loop_.launch(
            stream, key, static_cast<int>(budget), contributes, [&] {
                execution->capture_phases(this->plan_, 0, 0, end);
                const LaunchContext lc{ctx, frame, end - 1, 0};
                for (std::size_t k = 0; k < criteria_.size(); ++k)
                    criteria_[k]->enqueue_verdict(
                        lc, device_loop_.votes() + static_cast<int>(k));
            });
        // The loop's one sanctioned readback (end of loop, iron law 10).
        device_loop_.enqueue_retrieve(stream);
        for (auto* c : criteria_)
            c->enqueue_retrieve(ctx);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const LoopControl& lc = device_loop_.control();
        if (lc.invalid >= 0)
            throw std::logic_error(
                "Criterion '"
                + criteria_[static_cast<std::size_t>(lc.invalid)]->name()
                + "' returned Converged without declaring "
                  "contributes_to_convergence()");
        const bool stop = lc.verdict == static_cast<int>(Verdict::Stop);
        status_.converged = lc.verdict == static_cast<int>(Verdict::Converged);
        status_.stop_requested = stop;
        if (stop && lc.stop >= 0)
            status_.reason =
                criteria_[static_cast<std::size_t>(lc.stop)]->name();
        else if (status_.converged && lc.converged >= 0)
            status_.reason =
                criteria_[static_cast<std::size_t>(lc.converged)]->name();
        const cuda::LoopState st{std::max(lc.iterations - 1, 0), frame, ctx,
                                 metrics_};
        for (auto* c : criteria_)
            c->conclude(st);
        return lc.iterations;
    }

    /// @brief Mutable handle to this loop's iteration status (for the per-iteration
    /// `reset()`). **Owned here, not on the Context.**
    IterationStatus& mutable_outer_status() { return status_; }

    /// @brief Throw a clear exception when a required role or capability
    ///        is absent at `validate_components()` time.
    /// @param what Human-readable name of the missing requirement.
    [[noreturn]] static void throw_missing(const char* what) {
        throw std::runtime_error(std::string("driver build: missing required ")
                                 + what);
    }

    /// @brief Aggregate of pending-component facts for install_defaults /
    ///        require_*. Single pass over `pending_`.
    struct InfraScan {
        bool has_neighbor_list = false; ///< A NeighborProvider is registered.
        bool has_energy = false;        ///< Some plugin provides_energy().
        bool has_force = false;         ///< Some plugin provides_force().
        bool has_integrator = false;    ///< An Integrator kind is registered.
        bool has_optimizer = false;     ///< An Optimizer kind is registered.
        bool has_hessian = false;       ///< Some plugin provides_hessian().
        std::string neighbor_consumer_name; ///< First NeighborConsumer.
    };

    /// @brief Const scan: provide/require facts plus protocol probes.
    ///
    /// Energy/force come from `provides_*`. A nested driver reports them
    /// through the slot built at `on(phase).add`. No family type list,
    /// no `name()==langevin`.
    InfraScan scan_pending_infra_() const {
        InfraScan s;
        for_each_pending([&](const cuda::Component& c) {
            if (c.provides_energy())
                s.has_energy = true;
            if (c.provides_force())
                s.has_force = true;
            if (c.provides_hessian())
                s.has_hessian = true;
            if (dynamic_cast<const cuda::Integrator*>(&c))
                s.has_integrator = true;
            if (dynamic_cast<const cuda::Optimizer*>(&c))
                s.has_optimizer = true;
            if (c.as_neighbor_provider())
                s.has_neighbor_list = true;
            if (c.as_neighbor_consumer() && s.neighbor_consumer_name.empty())
                s.neighbor_consumer_name = c.name();
        });
        return s;
    }

    /// @brief Throw unless some plugin provides energy.
    void require_energy() const {
        if (!scan_pending_infra_().has_energy)
            throw_missing("energy source");
    }
    /// @brief Throw unless some plugin provides force.
    void require_force() const {
        if (!scan_pending_infra_().has_force)
            throw_missing("force source");
    }
    /// @brief Throw unless some plugin provides energy or force.
    void require_energy_or_force() const {
        const InfraScan s = scan_pending_infra_();
        if (!s.has_energy && !s.has_force)
            throw_missing("energy or force source");
    }
    /// @brief Throw unless an Integrator is registered.
    void require_integrator() const {
        if (!scan_pending_infra_().has_integrator)
            throw_missing("Integrator");
    }
    /// @brief Throw unless an Optimizer is registered.
    void require_optimizer() const {
        if (!scan_pending_infra_().has_optimizer)
            throw_missing("Optimizer");
    }
    /// @brief Throw unless some plugin assembles Hessian rows.
    void require_hessian() const {
        if (!scan_pending_infra_().has_hessian)
            throw_missing("hessian accumulator");
    }

    /// @brief Fail closed on incomplete split long-range electrostatics.
    void validate_long_range_contract_() const {
        struct Found {
            const cuda::Component* component = nullptr;
            LongRangeContract contract{};
        };

        std::optional<Found> real;
        std::optional<Found> reciprocal;
        std::unordered_set<const cuda::Component*> seen;

        for_each_pending([&](const cuda::Component& c) {
            if (!seen.insert(&c).second)
                return;
            const auto* participant = c.as_long_range_participant();
            if (!participant)
                return;
            const LongRangeContract contract =
                participant->long_range_contract();
            if (!std::isfinite(contract.alpha)
                || contract.alpha <= AccReal(0)) {
                throw std::runtime_error(
                    "Driver::build(): long-range component '" + c.name()
                    + "' reports invalid alpha "
                    + std::to_string(static_cast<double>(contract.alpha)));
            }
            std::optional<Found>* slot = nullptr;
            const char* role_name = nullptr;
            switch (contract.role) {
            case LongRangeRole::RealSpace:
                slot = &real;
                role_name = "real-space";
                break;
            case LongRangeRole::ReciprocalSpace:
                slot = &reciprocal;
                role_name = "reciprocal-space";
                break;
            default:
                throw std::runtime_error(
                    "Driver::build(): long-range component '" + c.name()
                    + "' reports an unknown role");
            }
            if (*slot) {
                throw std::runtime_error(
                    "Driver::build(): duplicate " + std::string(role_name)
                    + " long-range components '" + (*slot)->component->name()
                    + "' and '" + c.name() + "'");
            }
            *slot = Found{&c, contract};
        });

        if (!real && !reciprocal)
            return;
        if (!real) {
            throw std::runtime_error(
                "Driver::build(): reciprocal-space long-range component '"
                + reciprocal->component->name()
                + "' requires exactly one real-space partner");
        }
        if (!reciprocal) {
            throw std::runtime_error(
                "Driver::build(): real-space long-range component '"
                + real->component->name()
                + "' requires exactly one reciprocal-space partner");
        }

        const AccReal a = real->contract.alpha;
        const AccReal b = reciprocal->contract.alpha;
        const AccReal scale =
            std::max(AccReal(1), std::max(std::abs(a), std::abs(b)));
        const AccReal tolerance =
            AccReal(64) * std::numeric_limits<AccReal>::epsilon() * scale;
        if (std::abs(a - b) > tolerance) {
            throw std::runtime_error(
                "Driver::build(): long-range alpha mismatch between '"
                + real->component->name() + "' ("
                + std::to_string(static_cast<double>(a)) + ") and '"
                + reciprocal->component->name() + "' ("
                + std::to_string(static_cast<double>(b)) + ")");
        }
    }

    /// @brief Hand every force term to the configurational-temperature
    ///        consumers, or refuse a force term they cannot account for
    ///        (`cpu::Driver::negotiate_curvature_`): with a
    ///        `CurvatureConsumer` mounted, every `provides_force()` term
    ///        must be a `CurvatureSource` or an `ExternalDrive`.
    /// @see cuda/component/curvature_protocol.cuh
    void negotiate_curvature_() {
        std::vector<cuda::CurvatureConsumer*> consumers;
        std::unordered_set<const cuda::Component*> seen;
        for_each_pending_mut([&](cuda::Component& c) {
            if (!seen.insert(&c).second)
                return;
            if (cuda::CurvatureConsumer* cc = c.as_curvature_consumer())
                consumers.push_back(cc);
        });
        if (consumers.empty())
            return;
        std::vector<cuda::CurvatureSource*> sources;
        std::vector<const cuda::ExternalDrive*> drives;
        seen.clear();
        for_each_pending_mut([&](cuda::Component& c) {
            // Bindings, not components: dedup by identity.
            if (!seen.insert(&c).second)
                return;
            cuda::CurvatureSource* source = c.as_curvature_source();
            const cuda::ExternalDrive* drive = c.as_external_drive();
            if (source)
                sources.push_back(source);
            if (drive)
                drives.push_back(drive);
            if (c.provides_force() && !source && !drive)
                throw std::runtime_error(
                    "Driver::build(): force term '" + c.name()
                    + "' supplies no curvature (CurvatureSource) and is not "
                      "an ExternalDrive, so the configurational temperature "
                      "cannot account for it");
        });
        for (cuda::CurvatureConsumer* cc : consumers)
            cc->set_curvature_terms(sources, drives);
    }

    void throw_if_missing_neighbor_list_(const InfraScan& s,
                                         const char* driver_name,
                                         const char* setter_help) const {
        if (!s.neighbor_consumer_name.empty() && !s.has_neighbor_list) {
            throw std::runtime_error(std::string(driver_name)
                                     + "::build(): component '"
                                     + s.neighbor_consumer_name
                                     + "' is a pair evaluator but no "
                                       "neighbor list was registered. "
                                     + setter_help);
        }
    }

    void mark_built_from_pending_() {
        built_plugins_.clear();
        for (auto* c : this->plan_.components())
            built_plugins_.insert(c);
    }

    void flush_new_mounts_(const cpu::Frame* boundary_inputs = nullptr) {
        auto* execution =
            borrowed_backend_ ? borrowed_backend_ : this->backend_.get();
        if (!execution)
            return;
        rebind_from_live_table_();
        if (boundary_inputs)
            execution->validate_inputs(*boundary_inputs);
        Plan<cuda::Component> added;
        for (auto* c : this->plan_.components())
            if (c && !built_plugins_.count(c))
                added.lifecycle_only.push_back(c);
        // Acquire additions together so a later failed build rolls back every
        // new component from this refresh, preserving the accepted live set.
        execution->build_plan(added);
        for (auto* c : added.lifecycle_only)
            built_plugins_.insert(c);
    }

    void rebind_from_live_table_() {
        PlanBuilder<cuda::Component> builder;
        for (auto& pb : this->pending_) {
            typename PlanBuilder<cuda::Component>::Entry e;
            e.phase = pb.phase;
            e.order = pb.order;
            e.component = pb.component;
            builder.add(e);
        }
        this->plan_ = builder.build(ATV::slot_count<PhaseEnum>());
        this->plan_.kind = kind_of(PhaseEnum{});
        this->plan_.phase_names = phase_names(PhaseEnum{});
        this->plan_.lifecycle_only.assign(criteria_.begin(), criteria_.end());
        if (this->backend_ && !borrowed_backend_)
            this->backend_->load(this->plan());
        validate_long_range_contract_();
        validate_components();
    }

    /// @brief Preset hook — clear a singular setter slot whose name was unfixed.
    virtual void clear_singular_on_unfix_(std::string_view /*name_or_id*/) {}

    /// @brief Backend side of unmounting `c`: destroy it if it was built,
    ///        and drop it as a criterion.
    void release_mounted_(cuda::Component* c) {
        auto* execution =
            borrowed_backend_ ? borrowed_backend_ : this->backend_.get();
        if (execution && built_plugins_.count(c)) {
            Plan<cuda::Component> one;
            one.slots.resize(1);
            one.slots[0].ops.push_back({c});
            execution->destroy_plan(one);
            built_plugins_.erase(c);
        }
        std::erase(criteria_, c);
        std::erase_if(criteria_owned_,
                      [c](const auto& owned) { return owned.get() == c; });
    }

    // A singular slot holds one component. A re-call with a component of the
    // same name replaces the mounted one (LAMMPS `fix ID style args` with an
    // existing ID of the same style); another name is refused. Same rule as
    // `cpu::Driver::mount_singular_`.

    /// @brief Mount a singular component named `n` with `mount()`, replacing
    ///        a same-named occupant (unmounted after the newcomer is in);
    ///        re-mounting the borrowed `incoming` already there is a no-op.
    /// @throws std::invalid_argument when the slot holds another name.
    template <typename Mount>
    void mount_singular_(std::optional<std::string>& slot, const std::string& n,
                         const char* setter_name,
                         const cuda::Component* incoming, Mount&& mount) {
        this->require_mutable_();
        cuda::Component* old = nullptr;
        if (slot) {
            if (*slot != n)
                throw std::invalid_argument(
                    std::string(setter_name) + " already configured with '"
                    + *slot + "', rejected re-call with '" + n + "'");
            old = this->mounted_named_(n, criteria_);
            if (old == incoming)
                return;
        }
        slot = n;
        mount();
        if (!old)
            return;
        const auto planned = this->plan_.components();
        const bool in_plan =
            std::find(planned.begin(), planned.end(), old) != planned.end();
        this->erase_mounted_(old,
                             [&](cuda::Component* c) { release_mounted_(c); });
        // A compiled plan must not keep the retired one.
        if (in_plan)
            rebind_from_live_table_();
    }

    template <typename C>
    void set_singular_at_owned_(C&& comp, std::optional<std::string>& slot,
                                const char* setter_name, PhaseEnum phase,
                                int order) {
        static_assert(!std::is_lvalue_reference_v<C>);
        const std::string n = comp.name();
        mount_singular_(slot, n, setter_name, nullptr, [&] {
            this->on(phase).add(std::forward<C>(comp), order);
        });
    }

    template <typename C>
    void set_singular_at_ref_(C& comp, std::optional<std::string>& slot,
                              const char* setter_name, PhaseEnum phase,
                              int order) {
        const std::string n = comp.name();
        mount_singular_(slot, n, setter_name, &comp,
                        [&] { this->on(phase).add_ref(comp, order); });
    }

  protected:
    /// This loop's own status and metrics. **Not on the Context** — see LoopServices.
    IterationStatus status_{};
    ConvergenceMetrics metrics_{};
    /// Termination policies — plural, composed by severity. @see poll_criteria_
    std::vector<cuda::Criterion*> criteria_;
    std::vector<std::unique_ptr<cuda::Criterion>> criteria_owned_;
    Backend* borrowed_backend_ = nullptr;
    cuda::Frame* borrowed_frame_ = nullptr;
    /// Control word and WHILE graph of `run_device_loop_`.
    DeviceLoop device_loop_;
    bool launching_ = false; ///< True inside `step_once` / `launch()`.
    std::unordered_set<cuda::Component*> built_plugins_;
    std::optional<std::string> neighbor_set_;
};

} // namespace cuda
} // namespace ATV
