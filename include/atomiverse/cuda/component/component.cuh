/// @file cuda/component/component.cuh
/// @brief Component -- OOP base class for all simulation components.
///
/// Components follow a strict 3-phase lifecycle:
///   build()   -- one-time resource preparation (after Runtime + DeviceFrame exist)
///   launch()  -- per-step GPU work submission (pure GPU, zero D2H/sync/malloc)
///   destroy() -- resource cleanup
///
/// Two registration paths:
/// - `sim.set_observer(comp)` -- uses default_bindings().
/// - `sim.on(phase).add(comp)` -- explicit phase override.
///
/// CUDA-free header.
#pragma once
#include "atomiverse/core/input_change.h"
#include <cstdint>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/profile.h"
#include <cstddef>
#include <optional>
#include <string>
#include <typeinfo>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/types.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV
{
namespace cpu
{
class Frame;
} // namespace cpu
namespace cuda
{

class Evaluate;
class NeighborConsumer; // opt-in neighbor protocols (neighbor_protocol.cuh)
class NeighborProvider;
class LongRangeParticipant; // opt-in long-range protocol (long_range_protocol.cuh)
class TimestepProvider;     // opt-in timestep protocol (timestep_protocol.cuh)
class TimestepConsumer;
class ConstraintProvider; // opt-in constraint protocol (constraint_protocol.cuh)
class CurvatureSource;    // opt-in curvature protocols (curvature_protocol.cuh)
class ExternalDrive;
class CurvatureConsumer;
namespace driver::internal
{
struct InputGeometry;
}

/// @brief Context for one-time component build (after Runtime + DeviceFrame exist).
///
/// Passed to Component::build(). Components may perform cudaMalloc,
/// cudaMemcpy, cudaStreamSynchronize during build -- any host/device work.
///
/// @see Component::build()
struct BuildContext
{
    cuda::Context& runtime; ///< CUDA execution context (streams).
    cuda::Frame& frame;     ///< Device-resident system state + host metadata.
};

/// @brief Energy / virial a component consumes on the steps with
///        `step % every == phase` (`every` = 0: on no cadence step — only on
///        the run's reported final step and at setup, which evaluate the
///        energy always and the virial whenever any component demands it).
struct EvaluationDemand
{
    bool energy = false;
    bool virial = false;
    int every = 0;
    int phase = 0;
};

/// @brief Context for per-step GPU work submission.
///
/// Passed to Component::launch() every simulation step. launch() must
/// remain GPU-pure: only kernel launches, cudaMemsetAsync, cudaMemcpyAsync D2D.
///
/// @see Component::launch()
struct LaunchContext
{
    cuda::Context& runtime; ///< CUDA execution context (streams).
    cuda::Frame& frame;     ///< Device-resident system state + host metadata.
    int stage{};            ///< Current Plan slot index (erased — compare via `at()`).
    BigInt step{};          ///< Current simulation step index (0-based).
    bool initializing_forces = runtime.exec.initializing_forces;
    /// Set only by the minimizer's `final_output` pass: `step` is then the
    /// completed-iteration count itself.
    bool forced_final = false;
    bool forces_requested = runtime.exec.forces_requested;
    /// Potential energy wanted this step. An MD step clears it unless a
    /// consumer's demand falls on the step.
    bool energy_requested = runtime.exec.energy_requested;
    /// Virial wanted this step, same rule.
    bool stress_requested = runtime.exec.stress_requested;
    bool trial_evaluation = runtime.exec.trial_evaluation;
    // Set only on the alternate graph branches of a force-only step: other
    // writers add forces at the same time, and the launch may itself fork
    // independent work on its stream.
    bool concurrent_force = false;
    // A force tile launch can offer a smaller grid during graph capture.
    // Only the alternate captures use it.
    struct PairGridTrial
    {
        bool available = false;
        bool use_estimate = false;
    };
    PairGridTrial* pair_grid = nullptr;
    // Priority for the part of a concurrent force launch that should start
    // before the rest, zero for none (`graph_capture::prioritize`).
    int precedence = 0;
    // Only the alternate graph branches for independent projections.
    bool concurrent_projection = false;

    /// @brief Is the component running in `phase` right now? @see cpu::LaunchContext::at
    /// @tparam PhaseEnum The workflow Phase enum the component is bound in.
    /// @param phase The phase to test against.
    /// @return True when the current stage is that phase.
    template <typename PhaseEnum>
    [[nodiscard]] bool at(PhaseEnum phase) const
    {
        return stage == ATV::slot_of(phase);
    }
};

/// @brief Context for component resource cleanup.
///
/// Passed to Component::destroy() after the simulation loop completes.
/// Components must release all GPU resources allocated in build().
///
/// @see Component::destroy()
struct DestroyContext
{
    cuda::Context& runtime; ///< CUDA execution context (streams).
    cuda::Frame& frame;     ///< Device-resident system state + host metadata.
};

/// @brief Abstract base for simulation components.
///
/// A Component is a CPU-side facade for staged algorithmic behavior.
/// It owns configuration, persistent state, and lifecycle, but not the
/// global loop. Components follow a strict **build / launch / destroy**
/// lifecycle managed by the Backend.
///
/// Two registration paths:
/// @code{.cpp}
/// sim.set_observer(comp);                  // uses default_bindings()
/// sim.on(phase).add(comp, order); // explicit phase override
/// @endcode
///
/// @see Driver for the user-facing registration API
/// @see Backend for lifecycle dispatch
class Component
{
  public:
    virtual ~Component() = default;

    /// @brief Human-readable component name (the component part of its
    ///        profile key).
    /// @return Component identifier string.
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

    /// @brief RoleFlag set (mirrors cpu::Component). @see core/role.h
    [[nodiscard]] virtual Role role() const { return 0; }

    /// The backend publishes cell caches after these bindings complete.
    [[nodiscard]] virtual bool changes_box(int /*stage*/) const { return false; }

    /// @brief True when this component may make an orthorhombic cell
    ///        triclinic during the run (it writes tilt factors).
    ///
    /// Host-side kernel dispatch picks the orthorhombic or general-cell
    /// specialization from `Context::host_box.ortho`, and the host does not
    /// read back a cell the device changed. The backend scans this at
    /// `load()` and keeps `host_box.ortho` false for such a plan, so pair,
    /// neighbor and mask kernels run the general path (which still takes the
    /// orthorhombic branch at runtime while the published cell is
    /// orthorhombic). Default false.
    [[nodiscard]] virtual bool tilts_box() const { return false; }

    [[nodiscard]] virtual bool requires_system_stress() const { return false; }
    [[nodiscard]] virtual bool provides_system_stress() const { return false; }

    /// @brief Refuse a host Frame this component cannot run on. The backend
    ///        asks every component before it uploads anything, because
    ///        `build()` sees only device columns.
    /// @param frame Host Frame about to be uploaded.
    /// @param massless_sites Zero-mass atoms the loaded plan places
    ///        (`ConstraintProvider::n_massless_sites`).
    /// @throws std::invalid_argument saying what to correct.
    virtual void check_frame(const cpu::Frame& /*frame*/, int /*massless_sites*/) const {}

    /// @brief True when this plugin contributes a system energy term.
    /// @return Dimensionless predicate. Default false; energy kinds override.
    [[nodiscard]] virtual bool provides_energy() const { return false; }
    /// @brief Does this component publish per-atom charges?
    /// @return True for a charge updater.
    [[nodiscard]] virtual bool updates_owned_charges() const { return false; }
    /// @brief True when this plugin contributes a force / gradient term.
    /// @return Dimensionless predicate. Default false; force kinds override.
    [[nodiscard]] virtual bool provides_force() const { return false; }
    /// @brief True when this plugin assembles Hessian rows.
    /// @return Dimensionless predicate. Default false.
    [[nodiscard]] virtual bool provides_hessian() const { return false; }

    /// @brief What this component consumes from the force field, and how often.
    ///
    /// The backend ORs the demands whose cadence hits a step into that
    /// step's `energy_requested` / `stress_requested`; producers skip the
    /// accumulation, reductions and atomics of what nobody asked for. The
    /// last step of every run evaluates the energy (and the virial when
    /// anything demands it) so the retrieved Frame carries it. Default: a
    /// component that
    /// `requires_system_stress()` wants the virial every step.
    [[nodiscard]] virtual EvaluationDemand demand() const
    {
        EvaluationDemand d;
        if (requires_system_stress())
        {
            d.virial = true;
            d.every = 1;
        }
        return d;
    }

    /// @brief Supply a component's own list for a standalone single point.
    /// Explicit drivers validate the caller's neighbor provider.
    /// @param pass One-pass driver owned by the helper.
    /// @param frame Geometry in run units.
    virtual void register_standalone_neighbors(Evaluate& /*pass*/, cpu::Frame& /*frame*/) {}

    /// @brief Typed accessor for the consumer side of the opt-in
    ///        neighbor protocol (mirrors
    ///        `cpu::Component::as_neighbor_consumer()`).
    ///
    /// Pair evaluators (`cuda::Pair` subclasses) return `this`;
    /// `cuda::Driver` queries it to detect a missing neighbor list —
    /// no `dynamic_cast`, no `name()` matching. Default: not a consumer.
    /// @return The consumer view of this component, or `nullptr`.
    [[nodiscard]] virtual const NeighborConsumer* as_neighbor_consumer() const { return nullptr; }

    /// @brief Typed accessor for the supply side of the opt-in neighbor
    ///        protocol. `cuda::NeighborList` returns `this`. Default:
    ///        not a provider.
    /// @return The provider view of this component, or `nullptr`.
    [[nodiscard]] virtual const NeighborProvider* as_neighbor_provider() const { return nullptr; }
    /// @brief Typed accessor for split long-range electrostatics.
    ///        `cuda::CoulLong` / `cuda::KSpace` return `this`. Default: none.
    [[nodiscard]] virtual const LongRangeParticipant* as_long_range_participant() const { return nullptr; }
    /// @brief Supply side of the timestep protocol (the integrators).
    ///        `cuda::md::MD::install_defaults()` probes it. Default: none.
    [[nodiscard]] virtual const TimestepProvider* as_timestep_provider() const { return nullptr; }
    /// @brief Demand side of the timestep protocol (`cuda::MrecRecorder`).
    ///        Default: not a consumer.
    virtual TimestepConsumer* as_timestep_consumer() { return nullptr; }

    /// @brief Opt in to receiving original single-point coordinates.
    /// @return Geometry consumer or nullptr for resident coordinates.
    virtual driver::internal::InputGeometry* as_input_geometry() { return nullptr; }
    /// @brief Constraint protocol: components that remove degrees of
    ///        freedom (`cuda::md::FixSettle`, `cuda::md::FixRattle`). The
    ///        backend sums their counts into `Ndof`. Default: none.
    [[nodiscard]] virtual const ConstraintProvider* as_constraint() const { return nullptr; }
    /// @brief This component supplies the second derivatives of its energy.
    /// @see component/curvature_protocol.cuh
    virtual CurvatureSource* as_curvature_source() { return nullptr; }
    /// @brief This component is an applied drive, not part of the
    ///        interaction potential.
    /// @see component/curvature_protocol.cuh
    [[nodiscard]] virtual const ExternalDrive* as_external_drive() const { return nullptr; }
    /// @brief This component must be handed every curvature source and
    ///        drive of the run before it builds.
    /// @see component/curvature_protocol.cuh
    virtual CurvatureConsumer* as_curvature_consumer() { return nullptr; }

    /// @brief Scheduling trait (blocking or deferrable).
    /// @return Scheduling::blocking (default) or Scheduling::deferrable.
    [[nodiscard]] virtual Scheduling scheduling() const { return Scheduling::blocking; }

    /// @brief Execution frequency: 0 = every step, N = every Nth step.
    /// @return Step frequency. 0 means execute on every step.
    [[nodiscard]] virtual int frequency() const { return 0; }

    /// @brief Cadence phase: with `frequency() = N > 0` the backend launches
    ///        this component when `step % N == frequency_phase()`, `step`
    ///        being the zero-based index of the step in progress (the host
    ///        step counter — the gate never reads the device).
    ///
    /// Default 0 (steps 0, N, 2N, …). End-of-step output keyed on the
    /// completed-step count (incremented at the top of every step or iteration)
    /// returns `N - 1`, so it fires after steps N, 2N, …. A phase outside
    /// `[0, N)` matches no step: the component then runs only where the driver
    /// forces it (`samples_final_step`, `setup_output`).
    [[nodiscard]] virtual int frequency_phase() const { return 0; }

    /// @brief launch() may be captured once into a step graph and replayed.
    ///
    /// True only when launch() enqueues main-stream work that is a pure
    /// function of build-time state, device state and the step's
    /// `energy_requested` / `stress_requested` (never `ctx.step` or other
    /// host state that changes per step; the step is on
    /// `runtime.device_step`). The backend captures runs of such components
    /// into one graph per step signature. Default false: launched directly.
    [[nodiscard]] virtual bool graph_capturable() const { return false; }

    /// @brief What a launch of this component touches during a force-only
    ///        step. The backend runs force work side by side only as far as
    ///        these declarations show it to be independent.
    enum class ForceAccess
    {
        /// Anything else, and every component that does not say. Nothing
        /// moves across it.
        barrier,
        /// Overwrites the force columns or the system scalars, reads nothing.
        clear,
        /// Reads positions and cell, writes only its own pair list and the
        /// private storage of its rebuild hooks.
        neighbor_list,
        /// Reads positions, charges and cell, adds to forces atomically.
        force,
        /// As `force`, and reads the pair list.
        listed_force,
    };
    [[nodiscard]] virtual ForceAccess force_access() const { return ForceAccess::barrier; }

    /// @brief Whether the force of this component is a chain of short kernels,
    ///        each waiting for the one before. Beside one long kernel such a
    ///        chain waits for processors at every link and ends last, so the
    ///        backend may let its kernels go first.
    [[nodiscard]] virtual bool force_is_chain() const { return false; }

    /// @brief Whether `prepare_next_step` has work.
    [[nodiscard]] virtual bool prepares_next_step() const { return false; }
    /// @brief Compute a part of the next step's launch beside the forces of
    ///        this step.
    ///
    /// It may read the step counter, the atom tags and private state, and
    /// write private state only. The backend calls it where that saves time,
    /// or not at all: `launch` checks on the device that what it finds
    /// belongs to its step and its atoms, and computes it itself otherwise.
    virtual void prepare_next_step(const LaunchContext& /*ctx*/) {}

    /// @brief What a launch of this component does with the kinetic energy
    ///        and the kinetic stress in the system scalars. An MD step
    ///        computes them only where an operation can read them before
    ///        they are cleared, so only a component that never reads them
    ///        may say so.
    enum class KineticAccess
    {
        /// Reads them, and every component that does not say.
        reads,
        /// Never touches them.
        none,
        /// Adds them up from the velocities.
        accumulates,
        /// Overwrites them, reads nothing.
        clears,
    };
    [[nodiscard]] virtual KineticAccess kinetic_access() const { return KineticAccess::reads; }

    // Only built projection kernels that access their own rows and
    // private scratch can opt in. Compare the rows baked into the kernels,
    // never the tags or rules pending the next build.
    [[nodiscard]] bool independent_projection(const Component& other) const
    {
        const auto a = projection_rows_();
        if (!a.rows)
            return false;
        const auto b = other.projection_rows_();
        if (!b.rows || a.solver == b.solver || a.rows->size() != b.rows->size())
            return false;
        for (std::size_t i = 0; i < a.rows->size(); ++i)
            if ((*a.rows)[i] && (*b.rows)[i])
                return false;
        return true;
    }

    /// @brief The force-field term this component computes, which places it
    ///        on that term's rRESPA level (`ATV::md::respa_op_levels`);
    ///        none for anything else.
    /// @return Force kind, or an empty optional for a component without a force term.
    [[nodiscard]] virtual std::optional<ATV::md::RespaTerm> respa_term() const { return std::nullopt; }
    /// @brief Whether this component runs correctly under rRESPA. It then reads
    ///        `ctx.runtime.md. respa_level`; the rule is
    ///        `ATV::md::respa_op_levels`.
    /// @return True when the component implements the required level hooks.
    [[nodiscard]] virtual bool supports_respa() const { return false; }

    /// @brief Changes whenever state baked into a captured launch changes
    ///        (active count, attached hooks). Part of the step-graph key.
    [[nodiscard]] virtual std::uint64_t graph_epoch() const { return 0; }

    /// @brief Also run on the last step of every run, off cadence (thermo
    ///        prints on the final step). Default false.
    [[nodiscard]] virtual bool samples_final_step() const { return false; }

    /// @brief Default stage bindings. Empty = must bind explicitly via on().add().
    /// @return Vector of DefaultBinding (phase index + order pairs).
    [[nodiscard]] virtual std::vector<DefaultBinding> default_bindings() const { return {}; }

    /// @brief One-time resource preparation.
    ///
    /// Called once after Runtime and DeviceFrame are materialized.
    /// May perform cudaMalloc, D2H reads, sync -- any host/device work.
    /// All persistent GPU resources for repeated launch() must be created here.
    ///
    /// @param ctx Build context with Runtime and DeviceFrame references.
    virtual void build(const BuildContext& /*ctx*/) {}

    /// Whether a boundary input edit can preserve this component's lifecycle.
    /// Unknown components reject structural changes before any device mutation.
    [[nodiscard]] virtual bool supports_input_changes(InputChange changes) const
    {
        return !has_input_change(changes, InputChange::Identity);
    }
    /// Refresh input-derived caches without replaying one-time initialization.
    virtual void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*unused*/) {}

    /// @brief Per-step GPU work submission.
    ///
    /// Called every step during the simulation loop.
    /// Must remain GPU-pure: only kernel launches, cudaMemsetAsync,
    /// cudaMemcpyAsync D2D. Zero cudaMalloc, zero D2H, zero sync.
    ///
    /// @param ctx Launch context with Runtime, DeviceFrame, phase, and step.
    virtual void launch(const LaunchContext& ctx) = 0;

    /// @brief Host-side admission of one in-loop launch, on the stepping
    ///        thread, before its device work is enqueued.
    ///
    /// The backend calls it for every launch that passes the cadence gate
    /// (`frequency()` / `frequency_phase()` / `samples_final_step()`),
    /// whether `launch()` then runs eagerly or the step replays a captured
    /// graph that contains it — so it runs exactly once per in-loop
    /// execution even when `launch()` itself is not called. It must not
    /// touch the device. It is the one place a component may block the
    /// stepping thread, and only in one case: an asynchronous recorder whose byte budget is full
    /// waits here,
    /// on a host condition variable, until its writer frees space (lossless
    /// backpressure); with space it returns at once. A throw stops the run.
    /// Default: nothing.
    /// @param ctx Launch context of the launch being admitted.
    virtual void before_launch(const LaunchContext& ctx) { (void)ctx; }

    /// Opt in to the force-preparation schedule without advancing history.
    virtual void initialize_forces(const LaunchContext& /*ctx*/) {}

    /// @brief Output of the current state at the start of a run.
    ///
    /// The MD and minimizer drivers call it once per `run()` — fresh or
    /// continued — after the setup force evaluation and before the first
    /// step, eagerly (never inside a step graph), with `ctx.step` = the steps /
    /// iterations completed so far (0 on a fresh run) and
    /// `ctx.initializing_forces` set. The same purity rule as `launch()`
    /// applies: device work only, no D2H, no sync. Default: nothing. Recorders
    /// override it to write the initial state; their in-loop end_of_step writes
    /// are labelled with the completed-step count `ctx.step + 1`, so a frame
    /// labelled `s` is always the state after `s` steps.
    virtual void setup_output(const LaunchContext& /*ctx*/) {}

    /// @brief Forced output of the final state when a minimization stops before
    ///        its iteration budget (on any stop condition but the iteration
    ///        limit, the final step is written with every dump and thermo due).
    ///
    /// `cuda::minimizer::Minimize` calls it once after its loop — the stop
    /// is already host-visible there, so no device read is added — eagerly,
    /// with `ctx.step` = iterations completed and `ctx.forced_final` set.
    /// Recorders write the current state unless that step was already written.
    /// Same purity rule as `launch()`. Default: nothing.
    virtual void final_output(const LaunchContext& /*ctx*/) {}

    /// @brief Event: the end-of-run retrieve has synchronized the device and
    ///        written the host Frame back.
    ///
    /// The one point after setup where a component may read device-decided
    /// state synchronously and fail the run: a throw here
    /// propagates out of the driver's `run()`; the host Frame already holds
    /// the retrieved state. Default: nothing.
    ///
    /// @param ctx Runtime and device Frame of the finished run.
    virtual void on_retrieve(const BuildContext& /*ctx*/) {}

    /// @brief Resource cleanup.
    ///
    /// Called once after the simulation loop completes.
    /// Must release all resources allocated in build().
    /// Executed in reverse Plan order.
    ///
    /// @param ctx Destroy context with Runtime and DeviceFrame references.
    virtual void destroy(const DestroyContext& /*ctx*/) {}

    /// @brief Heap/device bytes this component owns (workspaces, rings,
    ///        comm buffers). Mirrors `cpu::Component::memory_bytes()`
    ///        so both backends report the same set. Default 0 for stateless
    ///        components.
    [[nodiscard]] virtual std::size_t memory_bytes() const { return 0; }

  protected:
    struct ProjectionRows
    {
        enum class Solver
        {
            rattle,
            settle
        };
        Solver solver{};
        const std::vector<bool>* rows = nullptr;
    };

  private:
    [[nodiscard]] virtual ProjectionRows projection_rows_() const { return {}; }
};

} // namespace cuda
} // namespace ATV
