/// @file cuda/driver/backend.cuh
/// @brief Backend -- GPU execution engine and component lifecycle manager.
///
/// Owns Runtime (CUDA streams), manages DeviceFrame lifecycle,
/// and dispatches the build / launch / destroy lifecycle on components.
/// CUDA-dependent, internal header -- only included by .cu files.
///
/// @see Driver for the user-facing facade that delegates to Backend
#pragma once

#include "atomiverse/core/precision.h"
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cuda/asynchronous/capture_buffer.cuh"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/nvtx.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

namespace ATV {

namespace cpu {
class Frame;
}

namespace cuda {

/// @brief GPU execution engine -- lifecycle manager + dispatcher.
///
/// Manages the full simulation lifecycle:
/// 1. init() -- create CUDA streams
/// 2. materialize() -- transfer Frame to device (DeviceFrame)
/// 3. build_components() -- one-time resource allocation
/// 4. run() / step() -- per-step kernel dispatch
/// 5. destroy_components() -- release build-time resources (reverse order)
/// 6. retrieve() -- transfer results back to host
/// 7. shutdown() -- free all device memory and streams
///
/// @see Driver::run() which orchestrates this full sequence
class Backend {
  public:
    /// @brief Create CUDA streams and populate Runtime.
    void init();

    /// @brief Select what runs record into this backend's profile.
    ///
    /// Clears the recorded samples (sites stay). At `components` and above
    /// every launch is bracketed by events of the backend's `EventRing`:
    /// eager launches by plain records, graph replays by the event-record
    /// nodes of their segment (graphs stay on); `scopes` adds the
    /// `ATV_PROFILE_SCOPE` regions. Intervals are harvested without host
    /// waits; the loop wall and step count are closed at `retrieve()`.
    /// `ProfileLevel::off` (the CUDA default) records nothing and captures
    /// graphs without event nodes.
    /// @param level What to record.
    void enable_profiling(ProfileLevel level);

    /// @brief The rank-local profile of the runs since `enable_profiling`.
    /// @return The profile (complete after `retrieve()`).
    const Profile& profile() const { return profile_; }

    /// @brief Bind a compiled Plan for execution.
    /// @param plan Plan to execute (non-owning reference, must outlive Backend usage).
    void load(const Plan<Component>& plan);

    /// @brief Materialize DeviceFrame from a host Frame (calls cpu::to_cuda).
    /// @param frame Host-side system state to transfer to device.
    void materialize(const cpu::Frame& frame);

    /// @brief Build all components in Plan order (calls Component::build).
    void build_components();

    /// @brief Build only the components in `plan` (mid-run remount).
    /// @param plan Temporary one-node (or subset) plan; does not replace
    ///        the loaded schedule.
    void build_plan(const Plan<Component>& plan);

    /// @brief Destroy only the components in `plan` (mid-run unfix).
    /// @param plan Temporary one-node (or subset) plan; does not replace
    ///        the loaded schedule.
    void destroy_plan(const Plan<Component>& plan);

    /// @brief Execute a half-open range of scheduled phases without counting a step.
    /// Frequencies, stream selection and profiling match the full-step dispatch.
    /// @param step_idx Zero-based simulation step passed to components.
    /// @param first_phase First included phase index [dimensionless].
    /// @param end_phase First excluded phase index [dimensionless].
    /// @throws std::invalid_argument If the range is outside the loaded plan.
    void execute_phases(BigInt step_idx, int first_phase, int end_phase);
    /// Dispatch a child schedule using the same lifecycle, requests and streams.
    /// A nested plan's launches get sites of their own node
    /// (`<child node>/<phase>/<component>`), inside the parent launch's
    /// interval.
    void execute_phases(const Plan<Component>& plan, BigInt step_idx,
                        int first_phase, int end_phase);

    /// @brief Record a child schedule into the capture running on the
    ///        compute stream (the body of a device-decided loop).
    ///
    /// Every op must be graph-capturable and scheduled on the compute
    /// stream; requests and frequencies match `execute_phases`. No profile
    /// interval is recorded per op: the loop is timed as one launch inside
    /// its parent's interval.
    /// @param plan Child plan.
    /// @param step_idx Step passed to the components (baked into the graph).
    /// @param first_phase First included phase index [dimensionless].
    /// @param end_phase First excluded phase index [dimensionless].
    /// @throws std::logic_error If the stream is not capturing or an op
    ///         cannot be captured.
    void capture_phases(const Plan<Component>& plan, BigInt step_idx,
                        int first_phase, int end_phase);

    /// Stable mutation lock borrowed by mounted child drivers.
    const bool* mutation_lock() const { return &dispatching_; }

    /// Establish force/scalar readiness without advancing the trajectory.
    void prepare_run(BigInt step_idx = 0);

    /// @brief Per-run output of the current state (LAMMPS `Output::setup`):
    ///        calls `setup_output` on every component of the MD plan with
    ///        `ctx.step` = `step_idx`, the steps completed so far. Eager,
    ///        device work only (no sync). No-op for other plans.
    void setup_output(BigInt step_idx);

    /// @brief Forced output of a minimization's final state (LAMMPS
    ///        `Min::run` on a stop before MAXITER): calls `final_output` on
    ///        every component of the minimizer plan with `ctx.step` =
    ///        `step_idx` (iterations completed). Eager, device work only.
    void final_output(BigInt step_idx);

    /// @brief Execute one simulation step (launch all components by phase).
    ///
    /// Never waits on the device (iron law 10): the step ends with an async
    /// copy of the fault word into a pinned ring, observed later by
    /// `fault_observed()`.
    /// @param step_idx Zero-based step index within the simulation.
    void step(BigInt step_idx);

    /// @brief True once a completed step reported a device fault.
    ///
    /// Non-blocking: the fault word is copied every `kFaultPollEvery` steps
    /// and only completed copies are read, so a fault is seen late. The device state froze at the
    /// faulting step, so a loop that stops issuing steps here loses nothing;
    /// `retrieve()` then reports the fault.
    bool fault_observed() const noexcept { return fault_observed_; }

    /// @brief Recover from an observed capacity fault of a growable device
    ///        reserve (the neighbor list's cluster-pair CSR).
    ///
    /// The error path (a sanctioned wait): synchronizes, reads the fault
    /// record and, when its only kind is `ForceFault::kCapacity` stamped at
    /// an MD step, asks every component to `grow_reserve` to the entries
    /// the fault required. When one grew, the fault is cleared, every
    /// captured graph is forgotten (re-keyed at the next capture) and the
    /// faulting step is returned: the device state is frozen just before
    /// its neighbor phase, and every frame captured since is void (skipped
    /// by its consumers), so `resume_step` of that step continues the run
    /// exactly. rRESPA runs and other fault kinds are not recovered.
    /// @return The faulting step, or -1 when the fault is not recoverable
    ///         (`retrieve()` then reports it).
    BigInt recover_capacity_fault();

    /// @brief Finish step @p step_idx from its neighbor phase (after
    ///        `recover_capacity_fault` returned it): the phases
    ///        [neighbor, end) run eagerly and the device step advances.
    /// @param step_idx The recovered step.
    void resume_step(BigInt step_idx);

    /// @brief Last step of the current MD run: it evaluates the energy (and
    ///        a demanded virial) whatever the cadences say, so `retrieve()`
    ///        returns the final state's scalars. -1: none.
    void set_report_step(BigInt step) noexcept { report_step_ = step; }

    /// @brief Re-evaluate forces, energy and a demanded virial at the
    ///        current state (a run that stopped before its report step).
    void evaluate_current(BigInt step_idx) {
        forces_ready_ = false;
        prepare_run(step_idx);
    }

    /// @brief Execute multiple simulation steps.
    /// @param n_steps Number of steps to execute.
    void run(int n_steps);

    /// @brief Destroy all components in reverse Plan order (calls Component::destroy).
    void destroy_components();

    /// @brief Retrieve results back to host Frame (calls cuda::to_cpu).
    /// @param frame Host-side Frame to populate with device results.
    /// @param copy_forces Retrieve forces; false preserves host force columns.
    void retrieve(cpu::Frame& frame, bool copy_forces = true);

    /// Compare with the last write-back and apply caller edits before continuation.
    void refresh_inputs(const cpu::Frame& frame);
    /// Classify and preflight edits before new component build can mutate state.
    InputChange validate_inputs(const cpu::Frame& frame) const;
    /// A failed evaluation cannot reuse partially advanced device inputs/forces.
    void mark_inputs_dirty() noexcept {
        inputs_dirty_ = true;
        forces_ready_ = false;
    }

    /// @brief Synchronize all CUDA streams.
    void sync();

    /// @brief Release all resources (CUDA streams, device memory).
    void shutdown();

    /// @brief The driver's shared asynchronous capture buffer.
    CaptureBuffer& capture() noexcept { return capture_; }
    const CaptureBuffer& capture() const noexcept { return capture_; }

    /// @brief Access the CUDA context (streams).
    cuda::Context& context() { return context_; }

    /// @brief Access the cuda::Frame.
    cuda::Frame& frame() { return frame_; }
    EvaluationTransaction& evaluation_transaction() { return evaluation_; }

  private:
    void publish_box_();
    /// `Ndof = 3N - 3 - n_constraints` over the loaded plan's constraint
    /// providers, before any component builds (thermostats cache it).
    void publish_dof_(const cpu::Frame& frame);
    /// Global constraint tallies per owning-atom type; `context_.md` holds
    /// a view (`publish_dof_`).
    std::vector<BigInt> constraints_by_type_;
    void observe_fault_(BigInt step_idx);
    void apply_demand_(LaunchContext& ctx, BigInt step) const;
    void execute_step_graphed_(BigInt step_idx);

    // ── One MD step walked into graph segments or launched eagerly ──
    /// A step action that is not a component launch.
    enum class Builtin : std::uint8_t {
        none,
        advance_step, ///< The device step counter.
        respa_load,   ///< LAMMPS `copy_flevel_f`.
        respa_store,  ///< LAMMPS `copy_f_flevel` (+ energy terms, virial).
        respa_sum,    ///< LAMMPS `sum_flevel_f` (+ energy terms, virial).
    };
    void walk_begin_(BigInt step_idx, bool graphed);
    /// Every op of `phase` that runs on rRESPA `level` (-1: every op), with
    /// `context_.md.respa_level` / `respa_loop` set for its launch.
    void walk_slot_(const Plan<Component>& plan, int phase, int level,
                    int iloop, BigInt step_idx);
    void walk_builtin_(Builtin builtin, int level, BigInt step_idx);
    void walk_end_(BigInt step_idx);
    void flush_segment_(BigInt step_idx);
    void run_builtin_(Builtin builtin, int level, cudaStream_t stream);
    /// One eager launch, bracketed in the ring and an NVTX range of `site`.
    void launch_eager_(const Operation<Component>& op, LaunchContext& ctx,
                       SiteId site);
    /// One captured launch of a segment entry (event nodes + NVTX range).
    void launch_captured_(Component& component, LaunchContext& ctx, SiteId site,
                          cudaStream_t stream);
    bool walk_graphed_ = false;
    std::size_t walk_ordinal_ = 0;

    // ── rRESPA (LAMMPS src/respa.cpp), single GPU ──
    /// Level of every op (`ATV::md::respa_op_levels`), the step's events
    /// and the per-level device stores; compiled at component build.
    void compile_respa_();
    void release_respa_() noexcept;
    void execute_step_respa_(BigInt step_idx, bool graphed);
    std::vector<std::vector<int>> respa_op_level_;
    std::vector<ATV::md::RespaEvent> respa_events_;
    fixed_t* respa_f_ = nullptr; ///< [level][fx|fy|fz rows], device.
    double* respa_e_ = nullptr;  ///< [level][energy terms, virial], device.
    std::size_t respa_rows_ = 0; ///< Force rows per level (3 * capacity).
    int respa_levels_ = 0;
    void sync_device_step_(BigInt step_idx);
    /// One `setup_output` (`final = false`) or `final_output` pass over the
    /// MD / minimizer plan's components at its end-of-iteration slot.
    void output_pass_(BigInt step_idx, bool final);
    void advance_device_step_(cudaStream_t stream);
    void forget_graphs_() noexcept;
    long long* device_step_ = nullptr; ///< context_.device_step storage.
    BigInt device_step_next_ = -1;     ///< Value the device copy holds next.
    /// The instances of one segment and, while profiling, the event-record
    /// nodes each instance carries.
    struct StepGraph {
        GraphRing ring;
        std::array<GraphBrackets, GraphRing::kDepth> brackets;
    };
    /// Step graphs keyed by the ordered (component, epoch, phase, flags)
    /// segment.
    std::map<std::vector<std::uintptr_t>, StepGraph> step_graphs_;
    /// Arm the next instance's event nodes and launch it.
    void launch_step_graph_(StepGraph& graph, cudaStream_t stream);
    /// One captured launch of a segment.
    struct SegmentEntry {
        Component* component; ///< Null: `builtin`.
        int phase;
        bool forces, energy, stress, box;
        Builtin builtin = Builtin::none;
        int level = -1;        ///< rRESPA level of the launch or builtin.
        int iloop = -1;        ///< rRESPA pass of the launch.
        SiteId site = kNoSite; ///< Profile site of the launch.
    };
    /// The graph a segment ordinal of the step resolved to last time, with
    /// the key it resolved: a steady step re-resolves every segment by one
    /// key comparison, with no allocation and no map lookup.
    struct SegmentMemo {
        std::vector<std::uintptr_t> key;
        StepGraph* graph = nullptr;
    };
    std::vector<SegmentEntry> segment_;       ///< Reused per step.
    std::vector<std::uintptr_t> segment_key_; ///< Reused per segment.
    std::vector<SegmentMemo> segment_memo_;   ///< Indexed by segment ordinal.
    std::vector<EvaluationDemand> demands_;   ///< MD plans only.
    bool gate_evaluation_ = false;
#ifdef ATV_GPU_HIP
    bool hip_md_graphs_ = false;
#endif
    bool virial_demanded_ = false;
    /// A loaded component `tilts_box()`: kernels must take the general-cell
    /// specialization even while the published cell is still orthorhombic,
    /// because the host never re-reads the cell the device shears.
    bool general_cell_ = false;
    BigInt report_step_ = -1;
    void forget_fault_();
    void release_fault_ring_();
    static constexpr int kFaultRing = 4;
    static constexpr int kFaultPollEvery = 64; ///< Steps between copies.
    unsigned* fault_ring_ = nullptr;           ///< Pinned fault-word copies.
    cudaEvent_t fault_ready_[kFaultRing] = {};
    bool fault_pending_[kFaultRing] = {};
    int fault_slot_ = 0;
    /// `<node>/runtime/fault_poll`: the site the fault-word copies count
    /// their bytes on (`Metric::bytes_d2h`); registered by `load`.
    SiteId fault_site_ = kNoSite;
    bool fault_observed_ = false;
    ATV::detail::ComponentLifecycle<Component> lifecycle_;
    EvaluationTransaction evaluation_;
    cpu::FrameInputSnapshot input_snapshot_;
    bool inputs_dirty_ = false;
    bool identity_dirty_ = false;
    bool forces_ready_ = false;
    bool dispatching_ = false;
    std::vector<std::pair<int, Component*>> force_bindings_;
    cuda::Context context_{}; ///< CUDA stream handles.
    /// Every asynchronous consumer's frames (published on context_.capture).
    CaptureBuffer capture_;
    cuda::Frame frame_{}; ///< Device-resident system state + host metadata.
    const Plan<Component>* plan_ =
        nullptr; ///< Non-owning pointer to compiled Plan.
    Profile profile_{"cuda", "cuda_event"}; ///< This backend's profile.
    /// Event pairs, NVTX site messages and device counters of the profile;
    /// events exist while the level is at least `components`.
    EventRing ring_;
    /// Profile sites of one dispatched plan, per slot and op, with the
    /// component each was registered for (a mismatch re-registers the slot:
    /// a nested plan gained a mount, or a new plan reuses the address).
    struct PlanSites {
        const Plan<Component>* plan = nullptr;
        std::vector<std::vector<std::pair<const Component*, SiteId>>> slots;
    };
    /// Heap-held: a nested dispatch may register its plan while the parent's
    /// walk holds a reference to its own entry.
    std::vector<std::unique_ptr<PlanSites>> plan_sites_;
    /// The sites of `plan` (registered on its first dispatch).
    PlanSites& sites_for_(const Plan<Component>& plan);
    /// The site of op `o` of `slot` in `plan`.
    SiteId site_of_(PlanSites& sites, const Plan<Component>& plan, int slot,
                    std::size_t o);
    /// The site of `component`'s first op in `plan`, or `kNoSite` for a
    /// lifecycle-only member.
    SiteId site_of_component_(PlanSites& sites, const Plan<Component>& plan,
                              const Component& component);
    /// NVTX messages of the loaded node: `<node>/run`, `/build`,
    /// `/retrieve`, `/step`.
    nvtx::String nvtx_run_{}, nvtx_build_{}, nvtx_retrieve_{}, nvtx_step_{};
    nvtx::RangeId run_range_{};
    /// Host wall clock of the open loop (first step → retrieve).
    std::chrono::steady_clock::time_point loop_t0_{};
    bool loop_open_ = false;
    BigInt loop_steps_ = 0;
    /// Close the open loop: its NVTX range, and the loop wall and step count
    /// into the profile (after the retrieve sync).
    void close_profiled_loop_();
};

} // namespace cuda
} // namespace ATV
