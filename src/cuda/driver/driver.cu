/// @file cuda/driver/driver.cu
/// @brief CUDA Backend implementation + Driver explicit instantiations.

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/precision.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#ifdef ATV_GPU_HIP
#include <cstdlib>
#include <string_view>
#endif
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/driver_template_impl.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/constraint_protocol.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/device/log_callback.h"
#include "atomiverse/cuda/device/timer.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"

namespace ATV {
namespace cuda {

// ── Backend ────────────────────────────────────────────────────────

void Backend::init() {
    cuda::register_log_callback();
    cudaStream_t main, defer;
    ATV_CUDA_CHECK(cudaStreamCreate(&main));
    context_.stream = main;
    // Retain each acquired stream immediately so failure cleanup can release
    // the first stream if creation of the second one fails.
    ATV_CUDA_CHECK(cudaStreamCreate(&defer));
    context_.defer_stream = defer;
    context_.exec.backend = this;
    context_.exec.evaluation_transaction = &evaluation_;
    // The shared capture buffer of the asynchronous consumers (allocated
    // when a run starts with consumers subscribed).
    context_.capture = &capture_;
    capture_.reset_stats();
    release_fault_ring_();
    ATV_CUDA_CHECK(cudaMallocHost(&fault_ring_, kFaultRing * sizeof(unsigned)));
    if (!device_step_)
        ATV_CUDA_CHECK(cudaMalloc(&device_step_, sizeof(long long)));
    context_.device_step = device_step_;
    device_step_next_ = -1;
    for (int i = 0; i < kFaultRing; ++i)
        ATV_CUDA_CHECK(
            cudaEventCreateWithFlags(&fault_ready_[i], cudaEventDisableTiming));
}

void Backend::release_fault_ring_() {
    for (int i = 0; i < kFaultRing; ++i) {
        if (fault_ready_[i])
            cudaEventDestroy(fault_ready_[i]);
        fault_ready_[i] = nullptr;
        fault_pending_[i] = false;
    }
    if (fault_ring_)
        cudaFreeHost(fault_ring_);
    fault_ring_ = nullptr;
    fault_slot_ = 0;
    fault_observed_ = false;
}

// A new frame or an explicit input/retry boundary starts with a clean fault
// record; drop copies of the old one (the caller has synchronized).
void Backend::forget_fault_() {
    for (bool& pending : fault_pending_)
        pending = false;
    fault_observed_ = false;
}

// Fold in every earlier copy whose event has completed, and every
// kFaultPollEvery steps append the fault word to the pinned ring. A copy on
// the compute stream orders the next kernel behind a DMA, so it is not paid
// every step; the device state froze at the faulting step, so observing it
// late loses nothing. cudaEventQuery never blocks; a slot still in flight is
// simply re-armed (faults are sticky, so a later copy carries the verdict).
void Backend::observe_fault_(BigInt step_idx) {
    if (!fault_ring_ || frame_.force_fault == nullptr)
        return;
    for (int i = 0; i < kFaultRing; ++i) {
        if (!fault_pending_[i])
            continue;
        const cudaError_t state = cudaEventQuery(fault_ready_[i]);
        if (state == cudaErrorNotReady)
            continue;
        ATV_CUDA_CHECK(state);
        fault_pending_[i] = false;
        fault_observed_ |= fault_ring_[i] != 0;
    }
    if (step_idx % kFaultPollEvery != 0)
        return;
    const auto stream = static_cast<cudaStream_t>(context_.stream);
    const int slot = fault_slot_;
    fault_slot_ = (fault_slot_ + 1) % kFaultRing;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&fault_ring_[slot],
                                   &frame_.force_fault->kinds, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaEventRecord(fault_ready_[slot], stream));
    fault_pending_[slot] = true;
}

namespace {
// Exactly the input columns consumed by cpu::to_cuda; arbitrary host-only
// custom fields do not change the single-GPU execution identity.
bool device_input(std::string_view block, const cpu::ColumnRef& column) {
    if (block != "atoms")
        return false;
    switch (static_cast<AtomFieldId>(column.wire_id)) {
    case AtomFieldId::x:
    case AtomFieldId::y:
    case AtomFieldId::z:
    case AtomFieldId::vx:
    case AtomFieldId::vy:
    case AtomFieldId::vz:
    case AtomFieldId::mass:
    case AtomFieldId::charge:
    case AtomFieldId::type:
    case AtomFieldId::atomic_number:
    case AtomFieldId::tag:
    case AtomFieldId::image:
    case AtomFieldId::num_bond:
    case AtomFieldId::bond_atom:
    case AtomFieldId::bond_type:
    case AtomFieldId::num_angle:
    case AtomFieldId::angle_atom:
    case AtomFieldId::angle_type:
    case AtomFieldId::num_dihedral:
    case AtomFieldId::dihedral_atom:
    case AtomFieldId::dihedral_type:
        return true;
    default:
        return false;
    }
}

__global__ void set_step_k(long long* step, long long value) { *step = value; }

__global__ void advance_step_k(long long* step) { ++*step; }

__global__ void publish_cell(const geom_t* cell, Box seed, Box* cache) {
    const Box previous = *cache;
    seed.resident = nullptr;
    seed.assign_cell(cell);
    bool changed = false;
    for (int k = 0; k < 9; ++k)
        changed |= !(seed.cell[k] == previous.cell[k]);
    seed.revision = previous.revision + (changed ? 1 : 0);
    *cache = seed;
}
} // namespace

void Backend::publish_box_() {
    publish_cell<<<1, 1, 0, static_cast<cudaStream_t>(context_.stream)>>>(
        frame_.box, context_.host_box,
        const_cast<Box*>(context_.host_box.resident));
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Backend::publish_dof_(const cpu::Frame& frame) {
    BigInt n_constraints = 0;
    if (plan_)
        for (const Component* c : plan_->components())
            if (const ConstraintProvider* cp = c->as_constraint())
                n_constraints += cp->n_constraints(frame);
    const BigInt ndof =
        ATV::md::degrees_of_freedom(frame.nlocal(), n_constraints);
    if (n_constraints > 0 && ndof <= 0)
        throw std::runtime_error(
            "CUDA backend: the constraints leave no degrees of freedom ("
            + std::to_string(n_constraints) + " constraints on "
            + std::to_string(frame.nlocal()) + " atoms)");
    context_.md.n_dof_global = ndof;

    // Per-type attribution for group thermostats (LAMMPS
    // `FixShake::dof(igroup)`); needs the `type` column to key on.
    constraints_by_type_.clear();
    const bool typed = frame.has("atoms", "type");
    if (typed && plan_)
        for (const Component* c : plan_->components())
            if (const ConstraintProvider* cp = c->as_constraint())
                cp->count_constraints_by_type(frame, constraints_by_type_);
    context_.md.n_constraints_by_type =
        constraints_by_type_.empty() ? nullptr : constraints_by_type_.data();
    context_.md.n_constraint_types =
        static_cast<int>(constraints_by_type_.size());
    context_.md.constraints_by_type_known = typed || n_constraints == 0;
}

void Backend::materialize(const cpu::Frame& frame) {
    forces_ready_ = false;
    forget_fault_();
    forget_graphs_();
    frame_ = cpu::to_cuda(frame);
    publish_dof_(frame);

    auto& box = context_.host_box;
    geom_t cell[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell[3 * i + j] = frame.box.cell()(i, j);
    box.assign_cell(cell);
    if (general_cell_)
        box.ortho = false; // see Component::tilts_box
    Box* resident = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&resident, sizeof(Box)));
    // Zeroed cache: the first publish is a cell change (revision 1).
    ATV_CUDA_CHECK(cudaMemset(resident, 0, sizeof(Box)));
    box.resident = resident;
    publish_box_();
    input_snapshot_.capture(frame, device_input);
    inputs_dirty_ = identity_dirty_ = false;
}

void Backend::load(const Plan<Component>& plan) {
    std::vector<std::pair<int, Component*>> bindings;
    if (plan.kind == PhaseKind::MD || plan.kind == PhaseKind::Minimizer)
        for (const auto& slot : plan.slots)
            for (const auto& op : slot.ops)
                bindings.emplace_back(slot.phase, op.component);
    if (bindings != force_bindings_)
        forces_ready_ = false;
    force_bindings_ = std::move(bindings);
    plan_ = &plan;
    forget_graphs_();
    // MD evaluates energy/virial only on steps a consumer asked for (LAMMPS
    // Integrate::ev_setup). Other plans keep their inherited requests.
    demands_.clear();
    gate_evaluation_ = plan.kind == PhaseKind::MD;
#ifdef ATV_GPU_HIP
    const char* graphs = std::getenv("ATV_HIP_MD_GRAPHS");
    hip_md_graphs_ = graphs && std::string_view(graphs) == "1";
#endif
    virial_demanded_ = false;
    general_cell_ = false;
    for (auto* component : plan.components())
        general_cell_ |= component->tilts_box();
    if (general_cell_)
        context_.host_box.ortho = false;
    report_step_ = -1;
    if (gate_evaluation_)
        for (auto* component : plan.components()) {
            const auto d = component->demand();
            if (d.every > 0 && (d.energy || d.virial))
                demands_.push_back(d);
            // A virial consumer on no cadence (every 0: thermo 0) still
            // reads it on the reported final step.
            virial_demanded_ |= d.virial;
        }
}

// LAMMPS Integrate::ev_set: a quantity is evaluated on a step when some
// consumer's cadence falls on it; the reported final step always evaluates
// the energy, and the virial when anyone uses it.
void Backend::apply_demand_(LaunchContext& ctx, BigInt step) const {
    if (!gate_evaluation_)
        return;
    bool energy = step == report_step_;
    bool virial = energy && virial_demanded_;
    for (const auto& d : demands_)
        if (step % d.every == d.phase) {
            energy |= d.energy;
            virial |= d.virial;
        }
    ctx.energy_requested &= energy;
    ctx.stress_requested &= virial;
}

void Backend::build_components() {
    forget_graphs_(); // captured segments bake component buffers
    build_plan(*plan_);
    compile_respa_();
    ATV_CUDA_CHECK(
        cudaStreamSynchronize(static_cast<cudaStream_t>(context_.stream)));
    if (timer_)
        timer_->impl()->flush();
}

void Backend::build_plan(const Plan<Component>& plan) {
    evaluation_.reserve(plan.components().size());
    BuildContext build{context_, frame_};
    DestroyContext destroy{context_, frame_};
    lifecycle_.build(
        plan, [&](Component& c) { c.build(build); },
        [&](Component& c) { c.destroy(destroy); });
}

void Backend::destroy_plan(const Plan<Component>& plan) {
    forget_graphs_();
    DestroyContext ctx{context_, frame_};
    lifecycle_.destroy(plan, [&](Component& c) { c.destroy(ctx); });
}

void Backend::prepare_run(BigInt step_idx) {
    // The capture buffer is (re)allocated only when its consumer set changed
    // at a run boundary; otherwise this is a flag test.
    if (plan_)
        capture_.ensure({context_, frame_});
    if (!plan_
        || (plan_->kind != PhaseKind::MD && plan_->kind != PhaseKind::Minimizer)
        || forces_ready_)
        return;
    struct DispatchGuard {
        bool& active;
        bool saved;
        ~DispatchGuard() { active = saved; }
    } guard{dispatching_, dispatching_};
    dispatching_ = true;
    auto visit = [&](const auto& slot, const auto& op, bool force_slot) {
        LaunchContext ctx{context_, frame_, slot.phase, step_idx};
        ctx.initializing_forces = true;
        ctx.forces_requested &= slot.forces_requested;
        // The initial evaluation is what run(frame, 0) reports, and what
        // a step-0 barostat reads: energy always, virial when demanded.
        ctx.stress_requested &=
            slot.stress_requested && (!gate_evaluation_ || virial_demanded_);
        if (force_slot)
            op.component->launch(ctx);
        else
            op.component->initialize_forces(ctx);
    };
    if (respa_events_.empty()) {
        plan_->prepare_forces([](int) {}, visit);
    } else {
        // LAMMPS Respa::setup: every level's forces from a clean start,
        // stored per level, then summed for the setup consumers.
        using P = ATV::md::Phase;
        struct RestoreLevel {
            DynamicsServices& md;
            ~RestoreLevel() { md.respa_level = md.respa_loop = -1; }
        } restore{context_.md};
        auto setup_phase = [&](P phase, int level) {
            const int s = slot_of(phase);
            const auto& slot = plan_->slots[static_cast<std::size_t>(s)];
            context_.md.respa_level = level;
            context_.md.respa_loop = level < 0 ? -1 : 0;
            for (std::size_t o = 0; o < slot.ops.size(); ++o) {
                const int op_level =
                    respa_op_level_[static_cast<std::size_t>(s)][o];
                if (level >= 0 && op_level >= 0 && op_level != level)
                    continue;
                visit(slot, slot.ops[o], phase == P::force);
            }
        };
        const auto stream = static_cast<cudaStream_t>(context_.stream);
        for (P phase :
             {P::post_integrate, P::pre_exchange, P::pre_neighbor, P::neighbor})
            setup_phase(phase, -1);
        for (int level = 0; level < respa_levels_; ++level) {
            setup_phase(P::pre_force, level);
            setup_phase(P::force, level);
            setup_phase(P::post_force, level);
            run_builtin_(Builtin::respa_store, level, stream);
        }
        run_builtin_(Builtin::respa_sum, -1, stream);
        setup_phase(P::end_of_step, -1);
    }
    forces_ready_ = true;
}

void Backend::setup_output(BigInt step_idx) {
    // LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
    // Sandia Corporation. GPL-2.0-only. Called by Run::command at the start
    // of every run — after Verlet::setup on a fresh one, alone (`run N pre
    // no`) on a continued one — and by Min::setup, to write dumps and thermo
    // for the current `update->ntimestep`. Each component applies its own
    // cadence and the `last_dump` never-twice rule; the launches are eager
    // (outside every step graph) and enqueue device work only.
    output_pass_(step_idx, /*final=*/false);
}

void Backend::final_output(BigInt step_idx) {
    // LAMMPS src/min.cpp Min::run, e8c4c278a8. Copyright (2003) Sandia
    // Corporation. GPL-2.0-only. A minimization that stops before MAXITER
    // sets next_dump / next_thermo to the current timestep and calls
    // output->write: the final state is written once (never twice).
    output_pass_(step_idx, /*final=*/true);
}

void Backend::output_pass_(BigInt step_idx, bool final) {
    if (!plan_)
        return;
    int phase = -1;
    if (plan_->kind == PhaseKind::MD)
        phase = slot_of(ATV::md::Phase::end_of_step);
    else if (plan_->kind == PhaseKind::Minimizer)
        phase = slot_of(ATV::minimizer::Phase::end_of_step);
    if (phase < 0)
        return;
    struct DispatchGuard {
        bool& active;
        bool saved;
        ~DispatchGuard() { active = saved; }
    } guard{dispatching_, dispatching_};
    dispatching_ = true;
    for (auto* component : plan_->components()) {
        LaunchContext ctx{context_, frame_, phase, step_idx};
        if (final) {
            ctx.forced_final = true;
            component->final_output(ctx);
        } else {
            ctx.initializing_forces = true; // LAMMPS update->setupflag
            component->setup_output(ctx);
        }
    }
}

#ifndef ATV_GPU_HIP
namespace {
__global__ void trial_gate_k(cudaGraphConditionalHandle handle,
                             const int* pending, int* remaining, int limit) {
    if (limit)
        *remaining = limit;
    else
        --*remaining;
    cudaGraphSetConditional(handle, *remaining > 0 && *pending);
}
} // namespace
#endif

void Backend::prepare_trial_loop(int max_trials, const int* pending,
                                 OptimizationServices::Tail tail, void* owner) {
#ifndef ATV_GPU_HIP
    const int phase = slot_of(ATV::minimizer::Phase::force);
    const auto& ops = plan_->slots.at(phase).ops;
    trial_graph_.reset();
    trial_epochs_.clear();
    if (timer_ || max_trials <= 0)
        return;
    for (const auto& op : ops) {
        if (!op.component->graph_capturable()
            || op.scheduling == Scheduling::deferrable)
            return;
        trial_epochs_.push_back(op.component->graph_epoch());
    }
    if (!trial_remaining_)
        ATV_CUDA_CHECK(cudaMalloc(&trial_remaining_, sizeof(int)));
    const auto main = static_cast<cudaStream_t>(context_.stream);
    const auto side = static_cast<cudaStream_t>(context_.defer_stream);
    trial_graph_.build([&] {
        cudaGraph_t graph = nullptr;
        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        cudaStream_t capturing = nullptr;
        try {
            cudaGraphConditionalHandle handle;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &handle, graph, 0, cudaGraphCondAssignDefault));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                side, graph, nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            capturing = side;
            trial_gate_k<<<1, 1, 0, side>>>(handle, pending, trial_remaining_,
                                            max_trials);
            cudaGraph_t captured;
            ATV_CUDA_CHECK(cudaStreamEndCapture(side, &captured));
            capturing = nullptr;
            cudaGraphNode_t gate;
            size_t count = 1;
            ATV_CUDA_CHECK(cudaGraphGetRootNodes(graph, &gate, &count));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = handle;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            cudaGraphNode_t node;
            ATV_CUDA_CHECK(
                cudaGraphAddNode(&node, graph, &gate, nullptr, 1, &params));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                main, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            capturing = main;
            execute_phases(0, phase, phase + 1);
            tail(owner, main);
            trial_gate_k<<<1, 1, 0, main>>>(handle, pending, trial_remaining_,
                                            0);
            ATV_CUDA_CHECK(cudaStreamEndCapture(main, &captured));
            capturing = nullptr;
            return graph;
        } catch (...) {
            if (capturing) {
                cudaGraph_t discard;
                cudaStreamEndCapture(capturing, &discard);
            }
            cudaGraphDestroy(graph);
            throw;
        }
    });
    trial_requests_ = {context_.exec.forces_requested,
                       context_.exec.energy_requested,
                       context_.exec.stress_requested};
    trial_owner_ = owner;
    trial_pending_ = pending;
    trial_tail_ = tail;
    trial_limit_ = max_trials;
#endif
}

void Backend::trial_loop(int max_trials, const int* pending,
                         OptimizationServices::Tail tail, void* owner) {
    const int phase = slot_of(ATV::minimizer::Phase::force);
#ifndef ATV_GPU_HIP
    const auto& ops = plan_->slots.at(phase).ops;
    const std::array requests{context_.exec.forces_requested,
                              context_.exec.energy_requested,
                              context_.exec.stress_requested};
    if (!timer_ && trial_graph_.ready() && requests == trial_requests_
        && !graph_capture::active(static_cast<cudaStream_t>(context_.stream))
        && trial_pending_ == pending && trial_tail_ == tail
        && trial_owner_ == owner && trial_limit_ == max_trials
        && trial_epochs_.size() == ops.size()
        && std::equal(ops.begin(), ops.end(), trial_epochs_.begin(),
                      [](const auto& op, auto epoch) {
                          return op.component->graph_epoch() == epoch;
                      })) {
        ATV_CUDA_CHECK(
            trial_graph_.launch(static_cast<cudaStream_t>(context_.stream)));
        return;
    }
#endif
    for (int i = 0; i < max_trials; ++i) {
        execute_phases(0, phase, phase + 1);
        tail(owner, context_.stream);
    }
}

void Backend::execute_phases(BigInt step_idx, int first_phase, int end_phase) {
    if (!plan_)
        throw std::invalid_argument("CUDA Backend has no loaded plan");
    execute_phases(*plan_, step_idx, first_phase, end_phase);
}

void Backend::execute_phases(const Plan<Component>& plan, BigInt step_idx,
                             int first_phase, int end_phase) {
    if (first_phase < 0 || end_phase < first_phase
        || end_phase > static_cast<int>(plan.slots.size()))
        throw std::invalid_argument(
            "CUDA Backend phase range is outside the loaded plan");
    // A nested driver dispatches from inside its parent's launch: keep the
    // parent's walk state.
    struct RestoreWalk {
        Backend& b;
        bool graphed, timed;
        ~RestoreWalk() {
            b.walk_graphed_ = graphed;
            b.walk_timed_ = timed;
        }
    } restore{*this, walk_graphed_, walk_timed_};
    walk_graphed_ = false;
    walk_timed_ = timer_ && !dispatching_;
    struct DispatchGuard {
        bool& active;
        bool saved;
        ~DispatchGuard() { active = saved; }
    } guard{dispatching_, dispatching_};
    dispatching_ = true;
    for (int phase = first_phase; phase < end_phase; ++phase) {
        walk_slot_(plan, phase, -1, -1, step_idx);
        // Per-phase syncs intentionally removed
        // (cuda-md-review-cleanup-03-launch-purity ac-005):
        //   - Components within a phase already serialize via CUDA's
        //     in-stream FIFO ordering. The previous unconditional
        //     `cudaStreamSynchronize(stream) + cudaStreamSynchronize(defer)`
        //     drained both streams 6× per step (per-phase × main + defer),
        //     ~80 µs/step pure host wait on Hopper for no semantic gain.
        //   - Asynchronous consumers freeze their step on the compute
        //     stream into the pinned capture buffer (in stream order, after
        //     the step's physics), so no cross-stream sync is needed.
        //   - End-of-run sync happens in Backend::sync() / retrieve(). No
        //     component waits on the device inside a step (iron law 10);
        //     host-consumed values arrive through async copies.
    }
}

void Backend::step(BigInt step_idx) {
    // A failed asynchronous consumer stops the run at the next step: a host
    // atomic flag, no device read.
    capture_.check();
    EvaluationTransaction::Scope evaluation(evaluation_);
    prepare_run(step_idx);
    sync_device_step_(step_idx);
    // Graph replay is optional on HIP. A profiled step stays eager so the
    // timer brackets every component.
    const bool graphed = gate_evaluation_ && !timer_
#ifdef ATV_GPU_HIP
                         && hip_md_graphs_
#endif
        ;
    if (!respa_events_.empty()) {
        execute_step_respa_(step_idx, graphed);
    } else if (graphed) {
        execute_step_graphed_(step_idx);
    } else {
        execute_phases(step_idx, 0, static_cast<int>(plan_->slots.size()));
        advance_device_step_(static_cast<cudaStream_t>(context_.stream));
    }
    if (!evaluation_.empty()) {
        sync();
        throw_if_force_fault(frame_);
    }
    observe_fault_(step_idx);
    if (timer_)
        timer_->step_done();
    evaluation.accept();
}

// The device step copy follows the host step; only a jump (new run, retry,
// continuation from another index) costs a launch.
void Backend::sync_device_step_(BigInt step_idx) {
    if (!device_step_ || device_step_next_ == step_idx)
        return;
    set_step_k<<<1, 1, 0, static_cast<cudaStream_t>(context_.stream)>>>(
        device_step_, static_cast<long long>(step_idx));
    ATV_CUDA_CHECK(cudaGetLastError());
    device_step_next_ = step_idx;
}

void Backend::advance_device_step_(cudaStream_t stream) {
    if (!device_step_)
        return;
    advance_step_k<<<1, 1, 0, stream>>>(device_step_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ++device_step_next_;
}

void Backend::forget_graphs_() noexcept {
    trial_graph_.reset();
    if (trial_remaining_)
        cudaFree(trial_remaining_);
    trial_remaining_ = nullptr;
    segment_memo_.clear();
    step_graphs_.clear();
}

// One MD step as replayed segments: consecutive graph-capturable main-stream
// components form a segment captured once per signature (components, phase,
// evaluation flags, rRESPA level, builtins) and replayed from a GraphRing;
// any other component is launched directly between segments. The device step
// advance closes the last segment. Launch order and stream order are those
// of execute_phases.
void Backend::execute_step_graphed_(BigInt step_idx) {
    walk_begin_(step_idx, /*graphed=*/true);
    struct DispatchGuard {
        bool& active;
        bool saved;
        ~DispatchGuard() { active = saved; }
    } guard{dispatching_, dispatching_};
    dispatching_ = true;
    for (const auto& slot : plan_->slots)
        walk_slot_(*plan_, slot.phase, -1, -1, step_idx);
    walk_end_(step_idx);
}

void Backend::walk_begin_(BigInt step_idx, bool graphed) {
    (void)step_idx;
    walk_graphed_ = graphed;
    walk_timed_ = !graphed && timer_ && !dispatching_;
    walk_ordinal_ = 0;
    segment_.clear();
}

void Backend::launch_eager_(const Operation<Component>& op, LaunchContext& ctx,
                            bool timed) {
    auto stream = static_cast<cudaStream_t>(
        (op.scheduling == Scheduling::deferrable) ? context_.defer_stream
                                                  : context_.stream);
    if (timed)
        timer_->impl()->begin(stream);
    try {
        op.component->launch(ctx);
    } catch (...) {
        if (timed) {
            try {
                timer_->impl()->end(stream, ctx.stage, op.component->name());
            } catch (...) {
                // Profiling failure must not replace the component error.
            }
            try {
                timer_->impl()->flush();
            } catch (...) {
                // Consume the pending batch even if recording end failed.
            }
        }
        throw;
    }
    if (op.component->changes_box(ctx.stage))
        publish_box_();
    if (timed)
        timer_->impl()->end(stream, ctx.stage, op.component->name());
}

void Backend::walk_slot_(const Plan<Component>& plan, int phase, int level,
                         int iloop, BigInt step_idx) {
    const auto& slot = plan.slots[static_cast<std::size_t>(phase)];
    if (slot.ops.empty())
        return;
    struct RestoreLevel {
        DynamicsServices& md;
        int level, iloop;
        ~RestoreLevel() {
            md.respa_level = level;
            md.respa_loop = iloop;
        }
    } restore{context_.md, context_.md.respa_level, context_.md.respa_loop};
    for (std::size_t o = 0; o < slot.ops.size(); ++o) {
        const auto& op = slot.ops[o];
        if (level >= 0 && !respa_op_level_.empty()) {
            const int op_level =
                respa_op_level_[static_cast<std::size_t>(phase)][o];
            if (op_level >= 0 && op_level != level)
                continue;
        }
        if (op.frequency > 0 && step_idx % op.frequency != op.frequency_phase
            && !(step_idx == report_step_
                 && op.component->samples_final_step()))
            continue;
        context_.md.respa_level = level;
        context_.md.respa_loop = iloop;
        LaunchContext ctx{context_, frame_, slot.phase, step_idx};
        ctx.forces_requested &= slot.forces_requested;
        ctx.stress_requested &= slot.stress_requested;
        apply_demand_(ctx, step_idx);
        // Host admission once per execution, replayed or not, before the
        // segment holding this launch is enqueued: the one point where a
        // full capture buffer may hold the stepping thread (iron law 10's
        // sanctioned exception), never inside a graph.
        op.component->before_launch(ctx);
        const bool box = op.component->changes_box(slot.phase);
        if (walk_graphed_ && op.scheduling != Scheduling::deferrable
            && op.component->graph_capturable()) {
            segment_.push_back({op.component, slot.phase, ctx.forces_requested,
                                ctx.energy_requested, ctx.stress_requested, box,
                                Builtin::none, level, iloop});
            continue;
        }
        flush_segment_(step_idx);
        launch_eager_(op, ctx, walk_timed_);
    }
    if (walk_timed_)
        timer_->impl()->flush();
}

void Backend::walk_builtin_(Builtin builtin, int level, BigInt step_idx) {
    if (walk_graphed_) {
        segment_.push_back(
            {nullptr, 0, false, false, false, false, builtin, level, -1});
        return;
    }
    (void)step_idx;
    run_builtin_(builtin, level, static_cast<cudaStream_t>(context_.stream));
}

void Backend::walk_end_(BigInt step_idx) {
    if (!walk_graphed_) {
        advance_device_step_(static_cast<cudaStream_t>(context_.stream));
        return;
    }
    walk_builtin_(Builtin::advance_step, -1, step_idx);
    flush_segment_(step_idx);
    ++device_step_next_;
}

void Backend::flush_segment_(BigInt step_idx) {
    if (segment_.empty())
        return;
    const auto stream = static_cast<cudaStream_t>(context_.stream);
    auto& key = segment_key_;
    key.clear();
    for (const auto& e : segment_) {
        key.push_back(reinterpret_cast<std::uintptr_t>(e.component));
        key.push_back(e.component ? static_cast<std::uintptr_t>(
                                        e.component->graph_epoch())
                                  : 0);
        key.push_back(static_cast<std::uintptr_t>(e.phase) << 4
                      | (e.forces ? 1u : 0u) | (e.energy ? 2u : 0u)
                      | (e.stress ? 4u : 0u) | (e.box ? 8u : 0u));
        key.push_back(static_cast<std::uintptr_t>(e.builtin) << 16
                      | static_cast<std::uintptr_t>(e.level + 1));
    }
    if (walk_ordinal_ >= segment_memo_.size())
        segment_memo_.resize(walk_ordinal_ + 1);
    SegmentMemo& memo = segment_memo_[walk_ordinal_++];
    if (memo.ring && memo.key == key) {
        ATV_CUDA_CHECK(memo.ring->launch(stream));
        segment_.clear();
        return;
    }
    auto found = step_graphs_.find(key);
    if (found == step_graphs_.end()) {
        // One capture per ring slot: a spliced conditional node (the
        // neighbor rebuild) allows a single instantiation per graph.
        auto capture = [&]() -> cudaGraph_t {
            cudaGraph_t graph = nullptr;
            ATV_CUDA_CHECK(cudaStreamBeginCapture(
                stream, cudaStreamCaptureModeThreadLocal));
            struct RestoreLevel {
                DynamicsServices& md;
                int level, iloop;
                ~RestoreLevel() {
                    md.respa_level = level;
                    md.respa_loop = iloop;
                }
            } restore{context_.md, context_.md.respa_level,
                      context_.md.respa_loop};
            try {
                for (const auto& e : segment_) {
                    if (!e.component) {
                        run_builtin_(e.builtin, e.level, stream);
                        continue;
                    }
                    context_.md.respa_level = e.level;
                    context_.md.respa_loop = e.iloop;
                    LaunchContext ctx{context_, frame_, e.phase, step_idx};
                    ctx.forces_requested = e.forces;
                    ctx.energy_requested = e.energy;
                    ctx.stress_requested = e.stress;
                    e.component->launch(ctx);
                    if (e.box)
                        publish_box_();
                }
            } catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        };
        GraphRing ring;
        ring.build(capture);
        found = step_graphs_.emplace(key, std::move(ring)).first;
    }
    memo.key = key;
    memo.ring = &found->second;
    ATV_CUDA_CHECK(found->second.launch(stream));
    segment_.clear();
}

// ── rRESPA ──────────────────────────────────────────────────────────────
//
// Structural port of LAMMPS src/respa.cpp (Respa::setup, Respa::run,
// Respa::recurse, copy_flevel_f, copy_f_flevel, sum_flevel_f),
// e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
// Corporation. GPL-2.0-only. The step's events come from
// `ATV::md::Respa::step_events`, the op levels from `respa_op_levels`, as on
// the CPU. Forces are 64-bit fixed point, so the level sum is exact. A level
// also stores its energy terms and virial: force kernels accumulate into the
// Frame's scalars, which `force_clear` resets on every level. Single GPU:
// rows never move and there are no ghost atoms to refresh.

namespace {

/// Number of `SystemScalars` energy terms, `energy` up to `kinetic`.
constexpr int kRespaEnergyTerms = static_cast<int>(
    (offsetof(SystemScalars, kinetic) - offsetof(SystemScalars, energy))
    / sizeof(double));
constexpr int kRespaScalars = kRespaEnergyTerms + 6;

__global__ void respa_store_scalars_k(const SystemScalars* scalars,
                                      double* out) {
    const int t = threadIdx.x;
    if (t < kRespaEnergyTerms)
        out[t] = (&scalars->energy)[t];
    else if (t < kRespaScalars)
        out[t] = scalars->stress[t - kRespaEnergyTerms];
}

__global__ void respa_sum_scalars_k(SystemScalars* scalars, const double* in,
                                    int levels) {
    const int t = threadIdx.x;
    if (t >= kRespaScalars)
        return;
    double total = 0;
    for (int k = 0; k < levels; ++k)
        total += in[k * kRespaScalars + t];
    if (t < kRespaEnergyTerms)
        (&scalars->energy)[t] = total;
    else
        scalars->stress[t - kRespaEnergyTerms] = total;
}

__global__ void respa_sum_forces_k(fixed_t* f, const fixed_t* in,
                                   std::size_t rows, int levels) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows)
        return;
    fixed_t total = in[i];
    for (int k = 1; k < levels; ++k)
        total += in[k * rows + i];
    f[i] = total;
}

} // namespace

void Backend::compile_respa_() {
    release_respa_();
    const auto* respa = context_.md.respa;
    if (!respa || !plan_ || plan_->kind != PhaseKind::MD)
        return;
    respa_op_level_ = ATV::md::respa_op_levels(*plan_, *respa);
    respa_events_ = respa->step_events();
    respa_levels_ = respa->levels();
    respa_rows_ = 3 * static_cast<std::size_t>(frame_.capacity());
    const std::size_t nf = respa_levels_ * respa_rows_;
    const std::size_t ne =
        static_cast<std::size_t>(respa_levels_) * kRespaScalars;
    ATV_CUDA_CHECK(cudaMalloc(&respa_f_, nf * sizeof(fixed_t)));
    ATV_CUDA_CHECK(cudaMalloc(&respa_e_, ne * sizeof(double)));
    const auto stream = static_cast<cudaStream_t>(context_.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(respa_f_, 0, nf * sizeof(fixed_t), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(respa_e_, 0, ne * sizeof(double), stream));
}

void Backend::release_respa_() noexcept {
    if (respa_f_)
        cudaFree(respa_f_);
    if (respa_e_)
        cudaFree(respa_e_);
    respa_f_ = nullptr;
    respa_e_ = nullptr;
    respa_rows_ = 0;
    respa_levels_ = 0;
    respa_op_level_.clear();
    respa_events_.clear();
}

void Backend::run_builtin_(Builtin builtin, int level, cudaStream_t stream) {
    fixed_t* f = frame_.atoms.fx; // fx|fy|fz: one block of 3 * capacity
    const std::size_t bytes = respa_rows_ * sizeof(fixed_t);
    switch (builtin) {
    case Builtin::none:
        return;
    case Builtin::advance_step:
        advance_step_k<<<1, 1, 0, stream>>>(device_step_);
        break;
    case Builtin::respa_load:
        ATV_CUDA_CHECK(cudaMemcpyAsync(f, respa_f_ + level * respa_rows_, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        return;
    case Builtin::respa_store:
        ATV_CUDA_CHECK(cudaMemcpyAsync(respa_f_ + level * respa_rows_, f, bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        respa_store_scalars_k<<<1, 32, 0, stream>>>(
            frame_.scalars, respa_e_ + level * kRespaScalars);
        break;
    case Builtin::respa_sum:
        respa_sum_forces_k<<<static_cast<unsigned>(
                                 (respa_rows_ + kDefaultBlock - 1)
                                 / kDefaultBlock),
                             kDefaultBlock, 0, stream>>>(
            f, respa_f_, respa_rows_, respa_levels_);
        respa_sum_scalars_k<<<1, 32, 0, stream>>>(frame_.scalars, respa_e_,
                                                  respa_levels_);
        break;
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Backend::execute_step_respa_(BigInt step_idx, bool graphed) {
    using P = ATV::md::Phase;
    using K = ATV::md::RespaEvent::Kind;
    walk_begin_(step_idx, graphed);
    struct DispatchGuard {
        bool& active;
        bool saved;
        ~DispatchGuard() { active = saved; }
    } guard{dispatching_, dispatching_};
    dispatching_ = true;
    const auto& plan = *plan_;
    auto walk = [&](P phase, int level, int iloop) {
        walk_slot_(plan, slot_of(phase), level, iloop, step_idx);
    };
    for (const auto& e : respa_events_) {
        switch (e.kind) {
        case K::load:
            walk_builtin_(Builtin::respa_load, e.level, step_idx);
            break;
        case K::integrate:
            walk(P::initial_integrate, e.level, e.iloop);
            walk(P::post_integrate, e.level, e.iloop);
            break;
        case K::neighbor:
            walk(P::pre_exchange, -1, -1);
            walk(P::pre_neighbor, -1, -1);
            walk(P::neighbor, -1, -1);
            break;
        case K::refresh:
            // LAMMPS comm->forward_comm at level 0: the neighbor list
            // republishes the drifted positions the pair kernels read.
            walk(P::neighbor, e.level, e.iloop);
            break;
        case K::force:
            walk(P::pre_force, e.level, e.iloop);
            walk(P::force, e.level, e.iloop);
            walk(P::post_force, e.level, e.iloop);
            break;
        case K::final:
            walk(P::final_integrate, e.level, e.iloop);
            break;
        case K::store:
            walk_builtin_(Builtin::respa_store, e.level, step_idx);
            break;
        }
    }
    // Respa::run: needed in case end_of_step() or output() use total force.
    walk_builtin_(Builtin::respa_sum, -1, step_idx);
    walk(P::end_of_step, -1, -1);
    walk_end_(step_idx);
}

void Backend::run(int n_steps) {
    for (int s = 0; s < n_steps; ++s)
        step(s);
}

void Backend::destroy_components() {
    forget_graphs_();
    release_respa_();
    // Every captured frame is consumed by live consumers before any of them
    // is destroyed (synchronizes the compute stream — teardown). A consumer
    // failure stays pending for retrieve().
    capture_.stop();
    DestroyContext ctx{context_, frame_};
    lifecycle_.destroy_all([&](Component& c) { c.destroy(ctx); });
}

void Backend::retrieve(cpu::Frame& frame, bool copy_forces) {
    sync();
    cuda::to_cpu(frame_, frame, copy_forces);
    input_snapshot_.capture(frame, device_input);
    inputs_dirty_ = identity_dirty_ = false;
    // Normal completion: every captured frame is consumed before run()
    // reports success, and a consumer failure fails the run here (once).
    std::exception_ptr failed;
    try {
        capture_.drain(/*raise=*/true);
    } catch (...) {
        failed = std::current_exception();
    }
    // End-of-run checks. Every component is asked; the first failure is
    // rethrown after. A backend driven without a loaded plan has no
    // components to ask.
    if (plan_ == nullptr) {
        if (failed)
            std::rethrow_exception(failed);
        return;
    }
    for (auto* component : plan_->components()) {
        try {
            component->on_retrieve({context_, frame_});
        } catch (...) {
            if (!failed)
                failed = std::current_exception();
        }
    }
    if (failed)
        std::rethrow_exception(failed);
}

InputChange Backend::validate_inputs(const cpu::Frame& frame) const {
    auto changes = input_snapshot_.changes(frame, device_input);
    if (identity_dirty_ || frame.nlocal() != frame_.n_atoms())
        changes |= InputChange::Identity;
    if (changes == InputChange::None && !inputs_dirty_)
        return changes;
    // Preflight the complete plan before touching device state or any cache.
    // A retry restores numeric inputs even if the caller returned to the last
    // checkpoint; that restoration is not a newly edited charge/identity.
    const auto invalidation =
        inputs_dirty_ ? changes | InputChange::Geometry | InputChange::Cell
                      : changes;
    for (auto* component : plan_->components())
        if (!component->supports_input_changes(invalidation))
            throw std::invalid_argument(
                "CUDA component '" + component->name()
                + "' does not support these input changes; its input-derived "
                  "caches require a new run object");
    return changes;
}

void Backend::refresh_inputs(const cpu::Frame& frame) {
    const auto changes = validate_inputs(frame);
    if (changes == InputChange::None && !inputs_dirty_)
        return;
    const auto invalidation =
        inputs_dirty_ ? changes | InputChange::Geometry | InputChange::Cell
                      : changes;
    sync();
    const bool restore_all = inputs_dirty_;
    mark_inputs_dirty();
    if (has_input_change(changes, InputChange::Identity)) {
        // Build replacement storage before releasing the current allocation.
        // The Frame object stays at the same address for borrowed method plans.
        auto replacement = cpu::to_cuda(frame);
        // Captures in flight read the old frame's state only from their
        // own slots; the buffer is re-laid out for the new population at
        // the next run start.
        capture_.stop();
        capture_.invalidate();
        cuda::destroy(frame_);
        frame_ = replacement;
        identity_dirty_ = true;
    } else {
        auto upload = changes;
        if (restore_all)
            upload |= InputChange::Geometry | InputChange::Velocity
                      | InputChange::Charge | InputChange::Cell;
        cuda::update_inputs(frame, frame_, upload);
    }
    auto& box = context_.host_box;
    geom_t cell[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell[3 * i + j] = frame.box.cell()(i, j);
    box.assign_cell(cell);
    if (general_cell_)
        box.ortho = false; // see Component::tilts_box
    publish_box_();
    publish_dof_(frame);
    // A reported scientific force fault belongs to the discarded evaluation.
    // Reset it only at an explicit input/retry boundary, never during a step.
    const ForceFault clean_fault{};
    ATV_CUDA_CHECK(cudaMemcpy(frame_.force_fault, &clean_fault,
                              sizeof(clean_fault), cudaMemcpyHostToDevice));
    forget_fault_();
    forget_graphs_();
    for (auto* component : plan_->components())
        component->invalidate_inputs(invalidation, {context_, frame_});
}

void Backend::sync() {
    ATV_CUDA_CHECK(
        cudaStreamSynchronize(static_cast<cudaStream_t>(context_.stream)));
    ATV_CUDA_CHECK(cudaStreamSynchronize(
        static_cast<cudaStream_t>(context_.defer_stream)));
}

void Backend::shutdown() {
    std::exception_ptr failure;
    auto cleanup = [&](auto&& operation) {
        try {
            operation();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    if (!lifecycle_.empty()) {
        // Drain both streams even when one reports an asynchronous error.
        cleanup([&] {
            ATV_CUDA_CHECK(cudaStreamSynchronize(
                static_cast<cudaStream_t>(context_.stream)));
        });
        cleanup([&] {
            ATV_CUDA_CHECK(cudaStreamSynchronize(
                static_cast<cudaStream_t>(context_.defer_stream)));
        });
        capture_.stop();
        DestroyContext ctx{context_, frame_};
        lifecycle_.destroy_all([&](Component& component) {
            cleanup([&] { component.destroy(ctx); });
        });
    }
    // Pinned slots and device words go while the streams still exist.
    capture_.release();
    if (context_.host_box.resident)
        cleanup([&] {
            ATV_CUDA_CHECK(
                cudaFree(const_cast<Box*>(context_.host_box.resident)));
        });
    cuda::destroy(frame_);
    frame_ = {};
    auto main = static_cast<cudaStream_t>(context_.stream);
    auto defer = static_cast<cudaStream_t>(context_.defer_stream);
    if (main)
        cleanup([&] { ATV_CUDA_CHECK(cudaStreamDestroy(main)); });
    if (defer)
        cleanup([&] { ATV_CUDA_CHECK(cudaStreamDestroy(defer)); });
    context_ = {};
    input_snapshot_.clear();
    inputs_dirty_ = identity_dirty_ = false;
    forces_ready_ = false;
    plan_ = nullptr;
    release_fault_ring_();
    forget_graphs_();
    release_respa_();
    if (device_step_)
        cleanup([&] { ATV_CUDA_CHECK(cudaFree(device_step_)); });
    device_step_ = nullptr;
    device_step_next_ = -1;
    cuda::unregister_log_callback();
    // Cleanup attempts every release; a poisoned CUDA context can still require
    // process restart. Reporting an error does not leave a live host-side ledger.
    if (failure)
        std::rethrow_exception(failure);
}

} // namespace cuda

// ── Explicit instantiations (CUDA) ───────────────────────────────

template class Driver<md::Phase, cuda::device_tag>;
template class Driver<minimizer::Phase, cuda::device_tag>;
template class Driver<evaluate::Phase, cuda::device_tag>;
template class Driver<scf::Phase, cuda::device_tag>;
#ifdef ATV_HAS_PW
template class Driver<pw::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_GPW
template class Driver<gpw::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
template class Driver<nddo::Phase, cuda::device_tag>;
#endif

} // namespace ATV
