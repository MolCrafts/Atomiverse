/// @file cpu/component/component.h
/// @brief cpu::Component — OOP base for CPU simulation components.
///
/// Lifecycle: build() → optional initial force evaluation → launch() × N → destroy().
/// Role is a RoleFlag set (see facade/component_role.h).
///
/// Intermediate kinds (Potential, HF, Integrator, …) live in their own
/// headers under this directory — one class per file. A concrete component
/// inherits one kind: Concrete → Kind → Component. Some kinds have a level
/// more for what their subclasses share (Pair, KSpace, DistanceConstraints).
#pragma once

#include <cstdint>

#include "atomiverse/core/input_change.h"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/types.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu
{

class DriverNode;
class Runtime;
class ConstraintProvider;
class NeighborConsumer;
class NeighborProvider;
class LongRangeParticipant;
class TimestepProvider;
class TimestepConsumer;
class CurvatureSource;
class ExternalDrive;
class CurvatureConsumer;

struct BuildContext
{
    cpu::Context& runtime;
    cpu::Frame& frame;
};

struct LaunchContext
{
    cpu::Context& runtime;
    cpu::Frame& frame;
    int stage{};
    BigInt step{};
    /// @brief When false, force-writing components should skip force writes
    ///        (MC energy-only trials).
    bool forces_requested = true;
    /// @brief When false, skip stress/virial writes independently of forces.
    bool stress_requested = true;

    template <typename PhaseEnum>
    [[nodiscard]] bool at(PhaseEnum phase) const
    {
        return stage == ATV::slot_of(phase);
    }
};

struct DestroyContext
{
    cpu::Context& runtime;
    cpu::Frame& frame;
};

/// @brief Abstract base for CPU simulation components.
///
/// Deliberately NOT a `ForwardPacker`. The extra-field forward path is
/// self-initiated — a plugin calls `ctx.md.comm->forward_comm(*this)` when
/// it has dirtied owned rows (the SETTLE and RATTLE constraints,
/// `ChargePacker::forward`) — so nothing in the engine scans for a packer
/// and no probe accessor is needed. Inheriting it here put three empty
/// virtuals in every component's vtable for the benefit of three classes.
/// @brief Liveness flag of one Component object.
///
/// A borrowed component (`add_ref`, `set_*_ref`) may be destroyed before the
/// driver that borrows it; the driver's teardown must then not call into it.
/// The Runtime records this flag when it builds the component and checks it
/// before `destroy()`. Copies and moves get a fresh flag: they are different
/// objects with their own lifetime.
class ComponentLifetime
{
  public:
    ComponentLifetime() = default;
    ComponentLifetime(const ComponentLifetime& /*unused*/) {}
    ComponentLifetime(ComponentLifetime&& /*unused*/) noexcept {}
    // NOLINTNEXTLINE(bugprone-unhandled-self-assignment): assignment keeps the own flag, so there is nothing to handle
    ComponentLifetime& operator=(const ComponentLifetime& /*unused*/) { return *this; }
    ComponentLifetime& operator=(ComponentLifetime&& /*unused*/) noexcept { return *this; }
    ~ComponentLifetime() { *alive_ = false; }

    /// @brief Shared view of the flag; false once the object is destroyed.
    /// @return Flag that outlives the object.
    [[nodiscard]] std::shared_ptr<const bool> token() const noexcept { return alive_; }

  private:
    std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
};

class Component
{
    friend class Runtime; // reads lifetime_ when it takes the object in

  public:
    virtual ~Component() = default;

    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief Reporting section of this component's profile site.
    ///
    /// Declared, never inferred from `name()`: the profiler scans for it when
    /// it registers the site at build. Each Kind base supplies its default
    /// (Potential → pair, Recorder → output, integrators / thermostats /
    /// barostats / constraints / observers / optimizers / movers / biases →
    /// modify, NeighborList → neigh, electronic methods → electronic);
    /// bonded styles override to bond, reciprocal-space solvers to kspace.
    /// @return The category (default `ProfileCategory::other`).
    [[nodiscard]] virtual ProfileCategory profile_category() const { return ProfileCategory::other; }

    /// @brief Behavioural RoleFlag set (may combine several flags).
    /// Default 0: main-loop required, may mutate the frame.
    [[nodiscard]] virtual Role role() const { return 0; }

    /// Nested loop boundary for lifecycle refresh and active-plan contracts.
    [[nodiscard]] virtual DriverNode* nested_node() const { return nullptr; }

    [[nodiscard]] virtual const NeighborConsumer* as_neighbor_consumer() const { return nullptr; }
    [[nodiscard]] virtual const NeighborProvider* as_neighbor_provider() const { return nullptr; }
    /// @brief Mutable supply side, for a driver that must CONFIGURE the
    /// neighbor structure it was handed (Monte Carlo forbids row reordering).
    /// Mirrors `as_timestep_consumer()`.
    virtual NeighborProvider* neighbor_provider() { return nullptr; }
    [[nodiscard]] virtual const LongRangeParticipant* as_long_range_participant() const { return nullptr; }
    [[nodiscard]] virtual const ConstraintProvider* as_constraint() const { return nullptr; }
    /// @brief This component owns the MD clock (integrators).
    /// @see component/timestep_protocol.h
    [[nodiscard]] virtual const TimestepProvider* as_timestep_provider() const { return nullptr; }
    /// @brief This component must be handed the nuclear timestep [fs].
    /// @see component/timestep_protocol.h
    virtual TimestepConsumer* as_timestep_consumer() { return nullptr; }
    /// @brief This force term supplies the second derivatives of its
    ///        energy (configurational temperature).
    /// @see component/curvature_protocol.h
    virtual CurvatureSource* as_curvature_source() { return nullptr; }
    /// @brief This force term is an applied drive outside the interaction
    ///        potential (excluded from the configurational temperature).
    /// @see component/curvature_protocol.h
    [[nodiscard]] virtual const ExternalDrive* as_external_drive() const { return nullptr; }
    /// @brief This component must be handed every curvature source and
    ///        drive of its run.
    /// @see component/curvature_protocol.h
    virtual CurvatureConsumer* as_curvature_consumer() { return nullptr; }
    /// @brief True for CommBrick / Neighbor engine ops the MD Verlet
    ///        coordinator calls by name. The Plan walk skips them.
    [[nodiscard]] virtual bool verlet_engine() const { return false; }

    /// @brief Plan needs a system-stress Observer (NPT / barostat).
    [[nodiscard]] virtual bool requires_system_stress() const { return false; }
    /// @brief Writes system stress meta (kinetic and/or assembled virial).
    [[nodiscard]] virtual bool provides_system_stress() const { return false; }

    /// @brief True when this plugin contributes a system energy term.
    /// @return Dimensionless predicate. Default false; energy kinds override.
    [[nodiscard]] virtual bool provides_energy() const { return false; }
    /// @brief True when this plugin contributes a force / gradient term.
    /// @return Dimensionless predicate. Default false; force kinds override.
    [[nodiscard]] virtual bool provides_force() const { return false; }
    /// @brief True when this plugin assembles Hessian rows.
    /// @return Dimensionless predicate. Default false.
    [[nodiscard]] virtual bool provides_hessian() const { return false; }
    /// @brief Rewrites owned per-atom charges mid-step (constant-potential
    /// electrode solvers). After writing `kAtom_charge` the solver calls
    /// `ChargePacker::forward(ctx)` so ghost rows see the new charges
    /// [e] before the force stages read them.
    [[nodiscard]] virtual bool updates_owned_charges() const { return false; }
    /// Requires all atoms on each executing rank (serial or full replica).
    /// Spatial decomposition must reject this component before partitioning.
    [[nodiscard]] virtual bool requires_full_frame() const { return false; }

    /// @brief Resolves global tags through the Frame tag index at run time.
    ///
    /// `DomainRuntime` frees the Frame tag index (and the DD mirror, ~50 B per
    /// atom each) when nothing needs it. "Nothing needs it" used to mean
    /// `!frame.has_bonded()`, which is wrong: a component can name atoms by
    /// **tag** and carry no topology at all. `FixSettle` does exactly that — it
    /// is handed water triples as tags, and rows are not identity (the spatial
    /// sort renumbers them at its own cadence). Declaring the need here keeps
    /// the index alive for the whole run, and under domain decomposition gets
    /// it rebuilt for the owned rows after the initial partition instead of
    /// dropped.
    ///
    /// A payload-free declaration, so it is a predicate here rather than an
    /// `as_*` protocol object — same shape as `requires_system_stress()`.
    [[nodiscard]] virtual bool requires_tag_index() const { return false; }

    /// @brief A trial evaluation of this component is as good as a committed one.
    ///
    /// True when `launch()` is a pure function of the Frame it is handed: no
    /// history, cache or side effect that depends on `exec.trial_evaluation` /
    /// `exec.initializing_forces` (no SCF guess staging, no bias deposition, no
    /// RNG stream). When every component of a minimizer's force phase says so,
    /// an optimizer may keep the forces and energy of the line-search trial it
    /// accepts instead of replaying the force phase at the same geometry
    /// (`OptimizeServices::trial_forces_reusable`). Opt-in: the default is
    /// false, so an unknown component always gets its committed evaluation.
    [[nodiscard]] virtual bool trial_invariant() const { return false; }

    /// @brief The force-field term this component computes, which places it
    ///        on that term's rRESPA level (`ATV::md::respa_op_levels`);
    ///        none for anything else.
    /// @return Force kind, or an empty optional for a component without a force term.
    [[nodiscard]] virtual std::optional<ATV::md::RespaTerm> respa_term() const { return std::nullopt; }
    /// @brief Whether this component runs correctly under rRESPA. It then reads
    ///        `ctx.md.respa_level` / `respa_loop`; the rule is
    ///        `ATV::md::respa_op_levels`.
    /// @return True when the component implements the required level hooks.
    [[nodiscard]] virtual bool supports_respa() const { return false; }

    [[nodiscard]] virtual Scheduling scheduling() const { return Scheduling::blocking; }
    [[nodiscard]] virtual int frequency() const { return 0; }
    /// @brief Cadence phase: with `frequency() = N > 0` the Runtime launches
    ///        this component when `step % N == frequency_phase()`, `step`
    ///        being the zero-based index of the step in progress.
    ///
    /// Default 0 (steps 0, N, 2N, …). End-of-step output keyed on the
    /// completed-step count (incremented at the top of every step or iteration)
    /// returns `N - 1`, so it fires after steps N, 2N, ….
    [[nodiscard]] virtual int frequency_phase() const { return 0; }

    /// @brief Identify mutable force parameters between runs on one Frame.
    /// @return A key that changes when the cached initial force must be
    /// recomputed. Components with fixed parameters return zero.
    [[nodiscard]] virtual std::uint64_t force_revision() const { return 0; }
    [[nodiscard]] virtual std::size_t memory_bytes() const { return 0; }
    [[nodiscard]] virtual std::vector<DefaultBinding> default_bindings() const { return {}; }

    /// @brief What this component needs of the ghost copies it uses.
    ///
    /// A **static property of the type**, in the same family as
    /// `default_bindings()`: hand back a `static constexpr` table and the
    /// Driver folds every mounted component's answer once at `build()`.
    /// Nothing here runs during a step and nothing allocates.
    ///
    /// @code{.cpp}
    /// static constexpr std::array kGhosts = {
    ///     GhostField::read_stable(kAtom_charge, "CoulLong"),
    ///     GhostField::read_each_step(kAtom_vx, "PairDpd"),
    ///     GhostField::reduce_to_owner(kAtom_fx, "PairX"),
    /// };
    /// std::span<const GhostField> declare_ghosts() const override {
    ///     return kGhosts;
    /// }
    /// @endcode
    ///
    /// This is a **Component-author** surface, like `launch()` — no user
    /// script ever writes a `GhostField`. Owned rows need no declaration;
    /// this is only about what has to travel and what guarantee it carries.
    ///
    /// `read_each_step` is a **freshness level**, not a lifecycle event: it
    /// says the value must be current when this component reads it, not that
    /// anything happens per step. To *act* at a point in the loop, bind to a
    /// `Phase` (`on(phase).add(...)`) — that is the engine's event system.
    ///
    /// @return This component's declarations; empty by default, because most
    ///         components only touch rows they already own.
    [[nodiscard]] virtual std::span<const GhostField> declare_ghosts() const { return {}; }

    /// Numeric inputs are read at launch. Population/schema changes require
    /// explicit support so an unknown row-indexed cache is never reused.
    [[nodiscard]] virtual bool supports_input_changes(InputChange changes) const
    {
        return !has_input_change(changes, InputChange::Identity);
    }
    /// Called after whole-plan preflight, before force/neighbor preparation.
    /// Update only owned caches; never replay initialization or reset a clock/RNG.
    virtual void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*unused*/) {}

    virtual void build(const BuildContext& ctx) { (void)ctx; }
    virtual void launch(const LaunchContext& ctx) = 0;
    /// Initialization hook for pre/post-force and scalar-finalization bindings.
    /// Default excludes observers and time propagation; force-slot evaluators
    /// use launch() with runtime.exec.initializing_forces set.
    /// Opt in only to establish forces at the current configuration.
    virtual void initialize_forces(const LaunchContext& ctx) { (void)ctx; }
    /// @brief Output of the current state at the start of a run.
    ///
    /// The MD and minimizer drivers call it once per `run()` — fresh or
    /// continued — after the setup force evaluation and before the first step,
    /// on every rank in lockstep, with `ctx.step` = the steps / iterations
    /// completed so far (0 on a fresh run). Default: nothing. Recorders
    /// override it to write the initial state; their in-loop end_of_step
    /// writes are labelled with the completed-step count `ctx.step + 1`, so
    /// a frame labelled `s` is always the state after `s` steps.
    virtual void setup_output(const LaunchContext& ctx) { (void)ctx; }
    /// @brief Forced output of the final state when a minimization stops before
    ///        its iteration budget (on any stop condition but the iteration
    ///        limit, the final step is written with every dump and thermo due).
    ///
    /// `cpu::minimizer::Minimize` calls it once after its loop, on every
    /// rank in lockstep, with `ctx.step` = iterations completed. Recorders
    /// write the current state unless that step was already written. Default:
    /// nothing.
    virtual void final_output(const LaunchContext& ctx) { (void)ctx; }
    virtual void destroy(const DestroyContext& ctx) { (void)ctx; }

  private:
    ComponentLifetime lifetime_;
};

} // namespace ATV::cpu
