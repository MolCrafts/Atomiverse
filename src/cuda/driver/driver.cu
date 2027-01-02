/// @file cuda/driver/driver.cu
/// @brief CUDA Backend implementation + Driver explicit instantiations.

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#ifdef ATV_GPU_HIP
#include <cstdlib>
#include <string_view>
#endif
#include <chrono>
#include <exception>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/driver_template_impl.h"
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/constraint_protocol.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/device/log_callback.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/driver/backend_traits.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/frame/types.cuh"

#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#endif
namespace ATV
{
namespace cuda
{

namespace
{
template <class Policy>
__global__ void vote_kernel(Policy policy, const ConvergenceMetrics* metrics, const int* enabled, Verdict* result)
{
    if (*enabled)
        *result = policy(*metrics);
}

struct FiniteEnergy
{
    __device__ Verdict operator()(const ConvergenceMetrics& metrics) const
    {
        return isfinite(metrics.energy) ? Verdict::Continue : Verdict::Stop;
    }
};
} // namespace

Criterion::DevicePolicy ForceConverged::device_policy() const
{
    // A derived class can override verdict without replacing this method.
    if (typeid(*this) != typeid(ForceConverged))
        return {};
    return [thresholds = thresholds_](const ConvergenceMetrics* metrics, BigInt, const int* enabled, Verdict* result,
                                      void* stream) {
        vote_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(thresholds, metrics, enabled, result);
    };
}

Criterion::DevicePolicy StopOnNaN::device_policy() const
{
    if (typeid(*this) != typeid(StopOnNaN))
        return {};
    return [](const ConvergenceMetrics* metrics, BigInt, const int* enabled, Verdict* result, void* stream) {
        vote_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(FiniteEnergy{}, metrics, enabled, result);
    };
}

// ── Backend ────────────────────────────────────────────────────────

void Backend::init_pass_()
{
    cuda::register_log_callback();
    cudaStream_t main = nullptr;
    cudaStream_t defer = nullptr;
    ATV_CUDA_CHECK(cudaStreamCreate(&main));
    context_.stream = main;
    // Retain each acquired stream immediately so failure cleanup can release
    // the first stream if creation of the second one fails.
    ATV_CUDA_CHECK(cudaStreamCreate(&defer));
    context_.defer_stream = defer;
    context_.exec.backend = this;
    context_.exec.evaluation_transaction = &evaluation_;
    context_.profile = &ring_;
    if (profile_.level() >= ProfileLevel::components)
        ring_.init(profile_);
    // The shared capture buffer of the asynchronous consumers (allocated
    // when a run starts with consumers subscribed).
    context_.capture = &capture_;
    capture_.reset_stats();
    release_fault_ring_();
    if (!device_step_)
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device_step_, sizeof(long long)));
    context_.device_step = device_step_;
    device_step_next_ = -1;
}

void Backend::init()
{
    init_pass_();
    ATV_CUDA_CHECK(cudaMallocHost(&fault_ring_, kFaultRing * sizeof(unsigned)));
    for (auto& ready : fault_ready_)
        ATV_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
}

void Backend::release_fault_ring_()
{
    for (int i = 0; i < kFaultRing; ++i)
    {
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
void Backend::forget_fault_()
{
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
void Backend::observe_fault_(BigInt step_idx)
{
    if (!fault_ring_ || frame_.force_fault == nullptr)
        return;
    for (int i = 0; i < kFaultRing; ++i)
    {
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
    auto* const stream = static_cast<cudaStream_t>(context_.stream);
    const int slot = fault_slot_;
    fault_slot_ = (fault_slot_ + 1) % kFaultRing;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&fault_ring_[slot], &frame_.force_fault->kinds, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream));
    profile_.add(fault_site_, Metric::bytes_d2h, sizeof(unsigned));
    ATV_CUDA_CHECK(cudaEventRecord(fault_ready_[slot], stream));
    fault_pending_[slot] = true;
}

namespace
{
// Exactly the input columns consumed by cpu::to_cuda; arbitrary host-only
// custom fields do not change the single-GPU execution identity.
bool device_input(std::string_view block, const cpu::ColumnRef& column)
{
    if (block != "atoms")
        return false;
    switch (static_cast<AtomFieldId>(column.wire_id))
    {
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

// Setup and the final rRESPA sum can fault without another integrator
// launch. Preserve any earlier refusal and stamp a late fault before the
// device counter advances, including on graph replay.
__global__ void finish_step_k(ForceFault* fault, const std::int64_t* tag, long long* step, long long setup_step,
                              const int* enabled = nullptr)
{
    if (enabled && !*enabled)
        return;
    forces_consumable(fault, tag, step, setup_step);
    if (step)
        ++*step;
}

// Reuse the resident cache and its device revision. The host copy
// provides the geometry for dispatch and launch estimates between runs.
bool update_host_box(Box& box, const cpu::Frame& frame, bool general_cell)
{
    geom_t cell[9];
    bool changed = false;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const int k = 3 * i + j;
            cell[k] = frame.box.cell()(i, j);
            changed |= cell[k] != box.cell[k];
        }
    }
    const bool was_ortho = box.ortho;
    box.assign_cell(cell);
    if (general_cell)
        box.ortho = false; // see Component::tilts_box
    return changed || was_ortho != box.ortho;
}

__global__ void publish_cell(const geom_t* cell, Box seed, Box* cache)
{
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

void Backend::publish_box_()
{
    publish_cell<<<1, 1, 0, static_cast<cudaStream_t>(context_.stream)>>>(frame_.box, context_.host_box,
                                                                          const_cast<Box*>(context_.host_box.resident));
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Backend::publish_dof_(const cpu::Frame& frame)
{
    BigInt n_constraints = 0;
    if (plan_)
    {
        for (const Component* c : plan_->components())
        {
            if (const ConstraintProvider* cp = c->as_constraint())
                n_constraints += cp->n_constraints(frame);
        }
    }
    const BigInt ndof = ATV::md::degrees_of_freedom(frame.nlocal(), n_constraints);
    if (n_constraints > 0 && ndof <= 0)
    {
        throw std::runtime_error("CUDA backend: the constraints leave no degrees of freedom (" +
                                 std::to_string(n_constraints) + " constraints on " + std::to_string(frame.nlocal()) +
                                 " atoms)");
    }
    context_.md.n_dof_global = ndof;

    // Per-type attribution for group thermostats (the constrained count); needs
    // the `type` column to key on.
    constraints_by_type_.clear();
    const bool typed = frame.has("atoms", "type");
    if (typed && plan_)
    {
        for (const Component* c : plan_->components())
        {
            if (const ConstraintProvider* cp = c->as_constraint())
                cp->count_constraints_by_type(frame, constraints_by_type_);
        }
    }
    context_.md.n_constraints_by_type = constraints_by_type_.empty() ? nullptr : constraints_by_type_.data();
    context_.md.n_constraint_types = static_cast<int>(constraints_by_type_.size());
    context_.md.constraints_by_type_known = typed || n_constraints == 0;
}

void Backend::check_frame_(const cpu::Frame& frame) const
{
    if (!plan_)
        return;
    int massless_sites = 0;
    for (const Component* c : plan_->components())
    {
        if (const ConstraintProvider* cp = c->as_constraint())
            massless_sites += cp->n_massless_sites();
    }
    for (const Component* c : plan_->components())
        c->check_frame(frame, massless_sites);
}

void Backend::materialize(const cpu::Frame& frame)
{
    check_frame_(frame);
    forces_ready_ = false;
    forget_fault_();
    forget_graphs_();
    frame_ = cpu::to_cuda(frame);
    publish_dof_(frame);

    auto& box = context_.host_box;
    update_host_box(box, frame, general_cell_);
    Box* resident = nullptr;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&resident, sizeof(Box)));
    // Zeroed cache: the first publish is a cell change (revision 1).
    ATV_CUDA_CHECK(cudaMemset(resident, 0, sizeof(Box)));
    box.resident = resident;
    publish_box_();
    input_snapshot_.capture(frame, device_input);
    inputs_dirty_ = identity_dirty_ = false;
}

void Backend::load(const Plan<Component>& plan)
{
    // A changed force argument (e.g. soft-core lambda) invalidates the
    // first Verlet half-kick's cached force as well as the captured graph.
    decltype(force_bindings_) bindings;
    if (plan.kind == PhaseKind::MD || plan.kind == PhaseKind::Minimizer)
    {
        for (const auto& slot : plan.slots)
        {
            for (const auto& op : slot.ops)
            {
                auto* c = op.component;
                const auto epoch = c && c->provides_force() ? c->graph_epoch() : 0;
                bindings.emplace_back(slot.phase, c, epoch);
            }
        }
    }
    if (bindings != force_bindings_)
        forces_ready_ = false;
    force_bindings_ = std::move(bindings);
    plan_ = &plan;
    context_.md.md_cadence = plan.kind == PhaseKind::MD;
    plan_sites_.clear();
    sites_for_(plan);
    const std::string node = plan.node_name();
    nvtx_run_ = nvtx::register_string(node + "/run");
    nvtx_build_ = nvtx::register_string(node + "/build");
    nvtx_retrieve_ = nvtx::register_string(node + "/retrieve");
    nvtx_step_ = nvtx::register_string(node + "/step");
    fault_site_ = profile_.register_site(ProfileKey{node, "runtime", ProfileCategory::other, "fault_poll", ""});
    // Captured step graphs stay valid across a reload: a segment is keyed by
    // what it bakes (component identity and graph epoch, phase, evaluation
    // flags, rRESPA level, builtins), so a plan with the same bindings --
    // every continued `run()` reloads its rebuilt Plan -- replays the
    // graphs it captured before, and a changed plan captures under new keys.
    // The one baked input a reload can change outside those keys is the
    // by-value cell shape (`host_box.ortho`), checked below.
    const bool was_ortho = context_.host_box.ortho;
    // MD evaluates energy/virial only on steps a consumer asked for. Other
    // plans keep their inherited requests.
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
    if (context_.host_box.ortho != was_ortho)
        forget_graphs_();
    report_step_ = -1;
    if (gate_evaluation_)
    {
        for (auto* component : plan.components())
        {
            const auto d = component->demand();
            if (d.every > 0 && (d.energy || d.virial))
                demands_.push_back(d);
            // A virial consumer on no cadence (every 0: thermo 0) still
            // reads it on the reported final step.
            virial_demanded_ |= d.virial;
        }
    }
    find_kinetic_readers_(plan);
}

// The kinetic energy lives from its producer at end_of_step to the clear in
// the pre_force phase of the next step. Only operations between the two can
// read it; a criterion is polled after every step. Any other arrangement
// keeps the producer on every step.
void Backend::find_kinetic_readers_(const Plan<Component>& plan)
{
    using P = ATV::md::Phase;
    using Access = Component::KineticAccess;
    kinetic_producer_ = nullptr;
    kinetic_readers_.clear();
    next_kinetic_readers_.clear();
    if (plan.kind != PhaseKind::MD || std::ranges::any_of(plan.lifecycle_only, [](const Component* c) {
            return c->kinetic_access() != Access::none;
        }))
        return;
    bool cleared = false;
    const Component* producer = nullptr;
    for (const auto& slot : plan.slots)
    {
        for (const auto& op : slot.ops)
        {
            switch (op.component->kinetic_access())
            {
            case Access::none:
                break;
            case Access::clears:
                if (slot.phase != slot_of(P::pre_force) || op.frequency > 0)
                    return;
                cleared = true;
                break;
            case Access::accumulates:
                if (slot.phase != slot_of(P::end_of_step) || producer || op.frequency > 0)
                    return;
                producer = op.component;
                break;
            case Access::reads:
                if (producer)
                    kinetic_readers_.push_back(op);
                else if (!cleared)
                    next_kinetic_readers_.push_back(op);
                break;
            }
        }
    }
    if (cleared)
        kinetic_producer_ = producer;
}

bool Backend::due_(const Operation<Component>& op, BigInt step) const
{
    return op.frequency <= 0 || step % op.frequency == op.frequency_phase ||
           (step == report_step_ && op.component->samples_final_step());
}

// Without a report step nobody has said which state is the last one: any
// step may be.
bool Backend::kinetic_read_(BigInt step) const
{
    return report_step_ < 0 || step == report_step_ ||
           std::ranges::any_of(
               kinetic_readers_, [&](const auto& op) { return due_(op, step); }) ||
           std::ranges::any_of(next_kinetic_readers_, [&](const auto& op) { return due_(op, step + 1); });
}

// A quantity is evaluated on a step when some consumer's cadence falls on it;
// the reported final step always evaluates the energy, and the virial when
// anyone uses it.
void Backend::apply_demand_(LaunchContext& ctx, BigInt step) const
{
    if (!gate_evaluation_)
        return;
    bool energy = step == report_step_;
    bool virial = energy && virial_demanded_;
    for (const auto& d : demands_)
    {
        if (step % d.every == d.phase)
        {
            energy |= d.energy;
            virial |= d.virial;
        }
    }
    ctx.energy_requested &= energy;
    ctx.stress_requested &= virial;
}

void Backend::build_components()
{
    const nvtx::Range range(nvtx_build_, ProfileCategory::other);
    forget_graphs_(); // captured segments bake component buffers
    build_plan(*plan_);
    compile_respa_();
    ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(context_.stream)));
}

void Backend::build_plan(const Plan<Component>& plan)
{
#ifdef ATV_HAS_POTENTIALS
    ATV::internal::Charmm14::check_plan<DihedralCharmm, Pair, PairLJCut, PairCoulCut>(
        plan, frame_, context_.units,
        [](const PairCoulCut& pair) { return std::pair{pair.excludes_14(), pair.constant_}; });
#endif
    evaluation_.reserve(plan.components().size());
    BuildContext build{context_, frame_};
    DestroyContext destroy{context_, frame_};
    PlanSites& sites = sites_for_(plan);
    lifecycle_.build(
        plan,
        [&](Component& c) {
            // The component's device allocations (a nested driver slot's
            // include its plan's) on its site.
            const SiteId site = site_of_component_(sites, plan, c);
            AllocationTally tally;
            {
                const AllocationScope scope(tally);
                c.build(build);
            }
            profile_.add(site, Metric::allocations, tally.count);
            profile_.add(site, Metric::allocation_bytes, tally.bytes);
        },
        [&](Component& c) { c.destroy(destroy); });
}

SiteId Backend::site_of_component_(PlanSites& sites, const Plan<Component>& plan, const Component& component)
{
    for (int s = 0; s < static_cast<int>(plan.slots.size()); ++s)
    {
        const auto& ops = plan.slots[static_cast<std::size_t>(s)].ops;
        for (std::size_t o = 0; o < ops.size(); ++o)
        {
            if (ops[o].component == &component)
                return site_of_(sites, plan, s, o);
        }
    }
    return kNoSite; // lifecycle-only (a criterion): no site
}

void Backend::destroy_plan(const Plan<Component>& plan)
{
    forget_graphs_();
    DestroyContext ctx{context_, frame_};
    std::erase_if(plan_sites_, [&](const auto& sites) { return sites->plan == &plan; });
    lifecycle_.destroy(plan, [&](Component& c) {
        profile_.release(&c);
        c.destroy(ctx);
    });
}

void Backend::prepare_run(BigInt step_idx)
{
    // The capture buffer is (re)allocated only when its consumer set changed
    // at a run boundary; otherwise this is a flag test.
    if (plan_)
        capture_.ensure({context_, frame_});
    if (!plan_ || (plan_->kind != PhaseKind::MD && plan_->kind != PhaseKind::Minimizer) || forces_ready_)
        return;
    const ATV::detail::ScopeExit guard([this, saved = dispatching_] { dispatching_ = saved; });
    dispatching_ = true;
    auto visit = [&](const auto& slot, const auto& op, bool force_slot) {
        LaunchContext ctx{context_, frame_, slot.phase, step_idx};
        ctx.initializing_forces = true;
        ctx.forces_requested &= slot.forces_requested;
        // The initial evaluation is what run(frame, 0) reports, and what
        // a step-0 barostat reads: energy always, virial when demanded.
        ctx.stress_requested &= slot.stress_requested && (!gate_evaluation_ || virial_demanded_);
        if (force_slot)
        {
            op.component->launch(ctx);
        }
        else
        {
            op.component->initialize_forces(ctx);
        }
    };
    if (respa_events_.empty())
    {
        prepare_forces(*plan_, visit);
    }
    else
    {
        // Every level's forces from a clean start, stored per level, then
        // summed for the setup consumers.
        using P = ATV::md::Phase;
        const ATV::detail::ScopeExit restore([this] { context_.md.respa_level = context_.md.respa_loop = -1; });
        auto setup_phase = [&](P phase, int level) {
            const int s = slot_of(phase);
            const auto& slot = plan_->slots[static_cast<std::size_t>(s)];
            context_.md.respa_level = level;
            context_.md.respa_loop = level < 0 ? -1 : 0;
            for (std::size_t o = 0; o < slot.ops.size(); ++o)
            {
                const int op_level = respa_op_level_[static_cast<std::size_t>(s)][o];
                if (level >= 0 && op_level >= 0 && op_level != level)
                    continue;
                visit(slot, slot.ops[o], phase == P::force);
            }
        };
        auto* const stream = static_cast<cudaStream_t>(context_.stream);
        for (P phase : {P::post_integrate, P::pre_exchange, P::pre_neighbor, P::neighbor})
            setup_phase(phase, -1);
        for (int level = 0; level < respa_levels_; ++level)
        {
            setup_phase(P::pre_force, level);
            setup_phase(P::force, level);
            setup_phase(P::post_force, level);
            run_builtin_(Builtin::respa_store, level, stream);
        }
        run_builtin_(Builtin::respa_sum, -1, stream);
        setup_phase(P::end_of_step, -1);
    }
    finish_step_k<<<1, 1, 0, static_cast<cudaStream_t>(context_.stream)>>>(frame_.force_fault, frame_.atoms.tag,
                                                                           nullptr, step_idx);
    ATV_CUDA_CHECK(cudaGetLastError());
    forces_ready_ = true;
}

void Backend::setup_output(BigInt step_idx)
{
    // Runs at the start of every run — after the force setup on a fresh one,
    // alone on a continued one — and of every minimization, to write
    // trajectories and thermo for the current step. Each component applies its
    // own cadence and never writes a step twice; the launches are eager
    // (outside every step graph) and enqueue device work only.
    output_pass_(step_idx, /*final=*/false);
}

void Backend::final_output(BigInt step_idx)
{
    // A minimization that stops before its iteration budget writes its final
    // state once (never twice).
    if (context_.opt.batch)
    {
        // Speculative slots after a terminal vote did not advance the device.
        loop_steps_ = device_step_next_ = step_idx;
    }
    output_pass_(step_idx, /*final=*/true);
}

void Backend::output_pass_(BigInt step_idx, bool final)
{
    if (!plan_)
        return;
    int phase = -1;
    if (plan_->kind == PhaseKind::MD)
    {
        phase = slot_of(ATV::md::Phase::end_of_step);
    }
    else if (plan_->kind == PhaseKind::Minimizer)
    {
        phase = slot_of(ATV::minimizer::Phase::end_of_step);
    }
    if (phase < 0)
        return;
    const ATV::detail::ScopeExit guard([this, saved = dispatching_] { dispatching_ = saved; });
    dispatching_ = true;
    for (auto* component : plan_->components())
    {
        LaunchContext ctx{context_, frame_, phase, step_idx};
        if (final)
        {
            ctx.forced_final = true;
            component->final_output(ctx);
        }
        else
        {
            ctx.initializing_forces = true;
            component->setup_output(ctx);
        }
    }
}

void Backend::execute_phases(BigInt step_idx, int first_phase, int end_phase)
{
    if (!plan_)
        throw std::invalid_argument("CUDA Backend has no loaded plan");
    execute_phases(*plan_, step_idx, first_phase, end_phase);
}

void Backend::execute_phases(const Plan<Component>& plan, BigInt step_idx, int first_phase, int end_phase)
{
    if (first_phase < 0 || end_phase < first_phase || end_phase > static_cast<int>(plan.slots.size()))
        throw std::invalid_argument("CUDA Backend phase range is outside the loaded plan");
    // A nested driver dispatches from inside its parent's launch: keep the
    // parent's walk state.
    const ATV::detail::ScopeExit restore([this, graphed = walk_graphed_] { walk_graphed_ = graphed; });
    walk_graphed_ = false;
    const ATV::detail::ScopeExit guard([this, saved = dispatching_] { dispatching_ = saved; });
    dispatching_ = true;
    for (int phase = first_phase; phase < end_phase; ++phase)
    {
        walk_slot_(plan, phase, -1, -1, step_idx);
        // No synchronization per phase: components of a phase are ordered by the stream, asynchronous
        // consumers copy their step on the compute stream into the pinned capture buffer, and the
        // run is
        // synchronized at its end (Backend::sync() / retrieve()).
    }
}

void Backend::enable_profiling(ProfileLevel level)
{
    const bool was_timing = profile_.level() >= ProfileLevel::components;
    const bool timing = level >= ProfileLevel::components;
    profile_.set_level(level);
    profile_.reset();
    loop_steps_ = 0;
    // Event-record nodes are captured only while timing: a level change
    // recaptures, so production graphs (`off`) carry none.
    if (timing != was_timing)
        forget_graphs_();
    if (!timing)
    {
        ring_.shutdown();
    }
    else if (context_.stream)
    {
        ring_.init(profile_);
    }
}

Backend::PlanSites& Backend::sites_for_(const Plan<Component>& plan)
{
    for (auto& sites : plan_sites_)
    {
        if (sites->plan == &plan)
            return *sites;
    }
    auto sites = std::make_unique<PlanSites>();
    sites->plan = &plan;
    sites->slots.resize(plan.slots.size());
    for (int s = 0; s < static_cast<int>(plan.slots.size()); ++s)
    {
        for (std::size_t o = 0; o < plan.slots[s].ops.size(); ++o)
            site_of_(*sites, plan, s, o);
    }
    plan_sites_.push_back(std::move(sites));
    return *plan_sites_.back();
}

SiteId Backend::site_of_(PlanSites& sites, const Plan<Component>& plan, int slot, std::size_t o)
{
    const auto& ops = plan.slots[static_cast<std::size_t>(slot)].ops;
    const Component* component = ops[o].component;
    if (sites.slots.size() != plan.slots.size())
        sites.slots.resize(plan.slots.size());
    auto& known = sites.slots[static_cast<std::size_t>(slot)];
    if (o < known.size() && known[o].first == component)
        return known[o].second;
    // A new plan, or a mount since the last dispatch: register (build-time
    // work, once per op) and name the site for NVTX.
    known.resize(ops.size(), {nullptr, kNoSite});
    const std::string node = plan.node_name();
    const std::string phase = plan.phase_name(slot);
    for (std::size_t k = 0; k < ops.size(); ++k)
    {
        if (known[k].first == ops[k].component)
            continue;
        const SiteId site = profile_.register_site(
            ProfileKey{node, phase, ops[k].component->profile_category(), ops[k].component->name(), ""},
            ops[k].component);
        ring_.name(profile_, site);
        known[k] = {ops[k].component, site};
    }
    return known[o].second;
}

void Backend::close_profiled_loop_()
{
    if (!loop_open_)
        return;
    nvtx::end(run_range_);
    if (profile_.level() >= ProfileLevel::components)
    {
        profile_.set_loop(std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_t0_).count(),
                          loop_steps_, static_cast<LocalInt>(frame_.n_atoms()), 0);
    }
    loop_open_ = false;
    loop_steps_ = 0;
}

void Backend::step(BigInt step_idx)
{
    // A failed asynchronous consumer stops the run at the next step: a host
    // atomic flag, no device read.
    capture_.check();
    profile_.set_step(step_idx);
    if (!loop_open_)
    {
        loop_t0_ = std::chrono::steady_clock::now();
        loop_open_ = true;
        run_range_ = nvtx::start(nvtx_run_, ProfileCategory::other, step_idx);
        ring_.mark_origin(static_cast<cudaStream_t>(context_.stream));
    }
    // Completed intervals of earlier steps, by non-blocking event queries.
    ring_.harvest_ready();
    const nvtx::Range range(nvtx_step_, ProfileCategory::other, step_idx);
    EvaluationTransaction::Scope evaluation(evaluation_);
    prepare_run(step_idx);
    sync_device_step_(step_idx);
    // Graph replay is optional on HIP. Profiling keeps graphs: replays are
    // timed by the event-record nodes of their segments.
    const bool graphed = gate_evaluation_
#ifdef ATV_GPU_HIP
                         && hip_md_graphs_
#endif
        ;
    if (!respa_events_.empty())
    {
        execute_step_respa_(step_idx, graphed);
    }
    else if (graphed)
    {
        execute_step_graphed_(step_idx);
    }
    else
    {
        execute_phases(step_idx, 0, static_cast<int>(plan_->slots.size()));
        advance_device_step_(static_cast<cudaStream_t>(context_.stream));
    }
    if (!evaluation_.empty())
    {
        sync();
        throw_if_force_fault(frame_);
    }
    if (!context_.opt.batch && plan_->kind != PhaseKind::SCF)
        observe_fault_(step_idx);
    ++loop_steps_;
    evaluation.accept();
}

// The device step copy follows the host step; only a jump (new run, retry,
// continuation from another index) costs a launch.
void Backend::sync_device_step_(BigInt step_idx)
{
    if (!device_step_ || device_step_next_ == step_idx)
        return;
    set_step_k<<<1, 1, 0, static_cast<cudaStream_t>(context_.stream)>>>(device_step_, static_cast<long long>(step_idx));
    ATV_CUDA_CHECK(cudaGetLastError());
    device_step_next_ = step_idx;
}

void Backend::advance_device_step_(cudaStream_t stream)
{
    if (!device_step_)
        return;
    run_builtin_(Builtin::advance_step, -1, stream);
    ++device_step_next_;
}

void Backend::forget_graphs_() noexcept
{
    segment_memo_.clear();
    step_graphs_.clear();
}

// One MD step as replayed segments: consecutive graph-capturable main-stream
// components form a segment captured once per signature (components, phase,
// evaluation flags, rRESPA level, builtins) and replayed from a GraphRing;
// any other component is launched directly between segments. The device step
// advance closes the last segment. Launch order and stream order are those
// of execute_phases.
void Backend::execute_step_graphed_(BigInt step_idx)
{
    walk_begin_(step_idx, /*graphed=*/true);
    const ATV::detail::ScopeExit guard([this, saved = dispatching_] { dispatching_ = saved; });
    dispatching_ = true;
    for (const auto& slot : plan_->slots)
        walk_slot_(*plan_, slot.phase, -1, -1, step_idx);
    walk_end_(step_idx);
}

void Backend::walk_begin_(BigInt step_idx, bool graphed)
{
    (void)step_idx;
    walk_graphed_ = graphed;
    walk_ordinal_ = 0;
    segment_.clear();
}

namespace
{
/// The running component site and the stream scopes record on, restored
/// when a (possibly nested) launch returns.
struct ActiveSite
{
    Profile& profile;
    EventRing& ring;
    SiteId site;
    cudaStream_t stream;
    std::uint8_t lane;
    ActiveSite(Profile& p, EventRing& r, SiteId next, cudaStream_t s, std::uint8_t l) noexcept
        : profile(p), ring(r), site(p.active()), stream(r.stream()), lane(r.lane())
    {
        profile.set_active(next);
        ring.set_stream(s, l);
    }
    ~ActiveSite()
    {
        profile.set_active(site);
        ring.set_stream(stream, lane);
    }
    ActiveSite(const ActiveSite&) = delete;
    ActiveSite& operator=(const ActiveSite&) = delete;
};
} // namespace

void Backend::launch_eager_(const Operation<Component>& op, LaunchContext& ctx, SiteId site)
{
    const bool deferred = op.scheduling == Scheduling::deferrable;
    auto* const stream = static_cast<cudaStream_t>(deferred ? context_.defer_stream : context_.stream);
    const std::uint8_t lane = deferred ? 1 : 0;
    const ActiveSite active(profile_, ring_, site, stream, lane);
    const nvtx::Range range(ring_.name(profile_, site), profile_.category(site), ctx.step);
    const EventRing::Ticket ticket = ring_.begin(stream, site, lane);
    try
    {
        op.component->launch(ctx);
    }
    catch (...)
    {
        try
        {
            ring_.end(ticket, stream);
        }
        catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
        {
            // Profiling failure must not replace the component error; the
            // open interval is counted as dropped at harvest_all.
        }
        throw;
    }
    if (op.component->changes_box(ctx.stage))
        publish_box_();
    ring_.end(ticket, stream);
    // Host enqueues of the component; a graphed component replays without
    // one, so `launches < calls` shows the graph at work.
    profile_.add(site, Metric::launches, 1);
}

void Backend::launch_captured_(Component& component, LaunchContext& ctx, SiteId site, cudaStream_t stream,
                               void (Component::*work)(const LaunchContext&))
{
    const ActiveSite active(profile_, ring_, site, stream, 0);
    // Pushed at capture time, so a node-level graph trace can attribute the
    // captured nodes to the site.
    const nvtx::Range range(ring_.name(profile_, site), profile_.category(site), ctx.step);
    const EventRing::Ticket ticket = ring_.begin(stream, site, 0);
    (component.*work)(ctx);
    ring_.end(ticket, stream);
}

void Backend::walk_slot_(const Plan<Component>& plan, int phase, int level, int iloop, BigInt step_idx)
{
    const auto& slot = plan.slots[static_cast<std::size_t>(phase)];
    if (slot.ops.empty())
        return;
    PlanSites& sites = sites_for_(plan);
    const ATV::detail::ScopeExit restore(
        [&md = context_.md, old_level = context_.md.respa_level, old_loop = context_.md.respa_loop] {
            md.respa_level = old_level;
            md.respa_loop = old_loop;
        });
    for (std::size_t o = 0; o < slot.ops.size(); ++o)
    {
        const auto& op = slot.ops[o];
        if (level >= 0 && !respa_op_level_.empty())
        {
            const int op_level = respa_op_level_[static_cast<std::size_t>(phase)][o];
            if (op_level >= 0 && op_level != level)
                continue;
        }
        if (!due_(op, step_idx) || (op.component == kinetic_producer_ && !kinetic_read_(step_idx)))
            continue;
        context_.md.respa_level = level;
        context_.md.respa_loop = iloop;
        LaunchContext ctx{context_, frame_, slot.phase, step_idx};
        ctx.forces_requested &= slot.forces_requested;
        ctx.stress_requested &= slot.stress_requested;
        apply_demand_(ctx, step_idx);
        // Host admission once per execution, replayed or not, before the
        // segment holding this launch is enqueued: the only point where a
        // full capture buffer may hold the stepping thread, never inside a graph.
        op.component->before_launch(ctx);
        const bool box = op.component->changes_box(slot.phase);
        const SiteId site = site_of_(sites, plan, phase, o);
        if (walk_graphed_ && op.scheduling != Scheduling::deferrable && op.component->graph_capturable())
        {
            segment_.push_back({op.component, slot.phase, ctx.forces_requested, ctx.energy_requested,
                                ctx.stress_requested, box, Builtin::none, level, iloop, site});
            continue;
        }
        flush_segment_(step_idx);
        launch_eager_(op, ctx, site);
    }
}

void Backend::walk_builtin_(Builtin builtin, int level, BigInt step_idx)
{
    if (walk_graphed_)
    {
        segment_.push_back({nullptr, 0, false, false, false, false, builtin, level, -1});
        return;
    }
    (void)step_idx;
    run_builtin_(builtin, level, static_cast<cudaStream_t>(context_.stream));
}

void Backend::walk_end_(BigInt step_idx)
{
    if (!walk_graphed_)
    {
        advance_device_step_(static_cast<cudaStream_t>(context_.stream));
        return;
    }
    walk_builtin_(Builtin::advance_step, -1, step_idx);
    flush_segment_(step_idx);
    ++device_step_next_;
}

void Backend::Replay::launch(EventRing& events, cudaStream_t stream)
{
    const int next = ring.next();
    events.arm(brackets[static_cast<std::size_t>(next)], ring.exec(next));
    ATV_CUDA_CHECK(ring.launch(stream));
}

Backend::ScheduleTrial::Sample::~Sample()
{
    if (start)
        cudaEventDestroy(start);
    if (stop)
        cudaEventDestroy(stop);
}

Backend::ScheduleTrial::ScheduleTrial(std::size_t schedules, bool carries_over)
    : samples(schedules * pairs), alternatives(schedules - 1), carries_over(carries_over)
{
    for (auto& sample : samples)
    {
        ATV_CUDA_CHECK(cudaEventCreate(&sample.start));
        ATV_CUDA_CHECK(cudaEventCreate(&sample.stop));
    }
}

// Time complete replays on successive real steps. Reverse each round
// to balance order, keeping the original schedule while events are in
// flight. The median limits the effect of occasional neighbor rebuilds.
bool Backend::ScheduleTrial::launch(Replay& selected, EventRing& events, cudaStream_t stream)
{
    const std::size_t count = alternatives.size() + 1;
    auto order = [count](std::size_t round, std::size_t i) { return round % 2 ? count - 1 - i : i; };
    if (launched < samples.size())
    {
        auto& sample = samples[launched];
        const auto choice = order(launched / count, launched % count);
        auto& schedule = choice ? alternatives[choice - 1] : selected;
        if (carries_over && !settled)
        {
            schedule.launch(events, stream);
            settled = true;
            return false;
        }
        settled = false;
        ATV_CUDA_CHECK(cudaEventRecord(sample.start, stream));
        schedule.launch(events, stream);
        ATV_CUDA_CHECK(cudaEventRecord(sample.stop, stream));
        ++launched;
        return false;
    }
    const auto state = cudaEventQuery(samples.back().stop);
    if (state == cudaErrorNotReady)
    {
        selected.launch(events, stream);
        return false;
    }
    ATV_CUDA_CHECK(state);
    // Compare the original schedules first. An alternative must beat
    // the current winner both in paired wins and in median step time.
    std::size_t winner = 0;
    std::array<float, pairs> best{};
    float median = 0;
    for (std::size_t choice = 0; choice < count; ++choice)
    {
        std::array<float, pairs> times{};
        int wins = 0;
        for (std::size_t i = 0; i < pairs; ++i)
        {
            const auto& sample = samples[i * count + order(i, choice)];
            ATV_CUDA_CHECK(cudaEventElapsedTime(&times[i], sample.start, sample.stop));
            wins += times[i] < best[i];
        }
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        if (choice == 0 || (wins >= 40 && sorted[pairs / 2] < median))
        {
            best = times;
            median = sorted[pairs / 2];
            winner = choice;
        }
    }
    if (winner)
        selected = std::move(alternatives[winner - 1]);
    selected.launch(events, stream);
    return true;
}

void Backend::launch_step_graph_(StepGraph& graph, cudaStream_t stream)
{
    if (graph.trial)
    {
        if (graph.trial->launch(graph.selected, ring_, stream))
            graph.trial.reset();
        return;
    }
    graph.selected.launch(ring_, stream);
}

void Backend::flush_segment_(BigInt step_idx)
{
    if (segment_.empty())
        return;
    auto* const stream = static_cast<cudaStream_t>(context_.stream);
    auto& key = segment_key_;
    key.clear();
    for (const auto& e : segment_)
    {
        key.push_back(reinterpret_cast<std::uintptr_t>(e.component));
        key.push_back(e.component ? static_cast<std::uintptr_t>(e.component->graph_epoch()) : 0);
        key.push_back(static_cast<std::uintptr_t>(e.phase) << 4 | (e.forces ? 1u : 0u) | (e.energy ? 2u : 0u) |
                      (e.stress ? 4u : 0u) | (e.box ? 8u : 0u));
        key.push_back(static_cast<std::uintptr_t>(e.builtin) << 16 | static_cast<std::uintptr_t>(e.level + 1));
    }
    if (walk_ordinal_ >= segment_memo_.size())
        segment_memo_.resize(walk_ordinal_ + 1);
    SegmentMemo& memo = segment_memo_[walk_ordinal_++];
    if (memo.graph && memo.key == key)
    {
        launch_step_graph_(*memo.graph, stream);
        segment_.clear();
        return;
    }
    auto found = step_graphs_.find(key);
    if (found == step_graphs_.end())
    {
        StepGraph built;
#ifndef ATV_GPU_HIP
        using Access = Component::ForceAccess;
        auto access = [](const SegmentEntry& e) {
            // The declarations cover force-only steps outside rRESPA.
            if (!e.component || e.level >= 0 || e.box || !e.forces || e.energy || e.stress)
                return Access::barrier;
            return e.component->force_access();
        };
        // A maximal range of declared operations: the pair list and the
        // accumulator clears, then forces. The clears commute with the
        // list, and a force depends on the list only if it says so. So
        // every other force can start as soon as the accumulators are zero.
        struct ForceRange
        {
            std::vector<SegmentEntry>::iterator begin, end;
            int branches = 0;
        };
        std::vector<ForceRange> force_ranges;
        std::vector<decltype(segment_.begin())> projections;
        if (plan_->kind == PhaseKind::MD)
        {
            // Both masks live as long as their device row tables. A
            // rebuild or rematerialization invalidates these graphs.
            for (auto it = segment_.begin(); segment_.end() - it >= 2; ++it)
            {
                const auto& next = *(it + 1);
                if (!it->component || !next.component || it->box || next.box || it->level >= 0 || next.level >= 0 ||
                    it->phase != next.phase)
                    continue;
                if (it->phase != slot_of(ATV::md::Phase::initial_integrate) &&
                    it->phase != slot_of(ATV::md::Phase::post_integrate) &&
                    it->phase != slot_of(ATV::md::Phase::final_integrate))
                    continue;
                if (it->component->independent_projection(*next.component))
                {
                    projections.push_back(it);
                    ++it;
                }
            }
            for (auto it = segment_.begin(); it != segment_.end();)
            {
                ForceRange range{it, it};
                bool lists = false;
                bool listed = false;
                for (; range.end != segment_.end(); ++range.end)
                {
                    const auto a = access(*range.end);
                    const bool prepares = a == Access::clear || a == Access::neighbor_list;
                    if (a == Access::barrier || (prepares && (range.branches || (lists && a != Access::clear))))
                        break;
                    lists |= a == Access::neighbor_list;
                    range.branches += a == Access::force || (a == Access::listed_force && !listed);
                    listed |= a == Access::listed_force;
                }
                it = range.end == it ? it + 1 : range.end;
                if (range.branches > 1)
                    force_ranges.push_back(range);
            }
        }
#endif
        LaunchContext::PairGridTrial pair_grid;
        [[maybe_unused]] bool overlap = false;
        // Part of an overlapped schedule: the pair list and chains of short
        // force kernels go ahead of the others, and work of the next step
        // fills the gaps.
        [[maybe_unused]] bool ahead = false;
        [[maybe_unused]] int priority = 0;
        [[maybe_unused]] std::vector<SegmentEntry> preparing;
        [[maybe_unused]] bool overlap_projections = false;
        // One capture per ring slot: a spliced conditional node (the
        // neighbor rebuild) allows a single instantiation per graph. While
        // profiling, each capture carries its own event-record nodes.
        auto capture = [&](Replay& replay, int slot) -> cudaGraph_t {
            cudaGraph_t graph = nullptr;
            ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            ring_.begin_capture(replay.brackets[static_cast<std::size_t>(slot)]);
            const ATV::detail::ScopeExit restore(
                [&md = context_.md, old_level = context_.md.respa_level, old_loop = context_.md.respa_loop] {
                    md.respa_level = old_level;
                    md.respa_loop = old_loop;
                });
            try
            {
                auto launch = [&](const SegmentEntry& e, bool concurrent_force = false,
                                  bool concurrent_projection = false,
                                  void(Component::* work)(const LaunchContext&) = & Component::launch) {
                    if (!e.component)
                    {
                        run_builtin_(e.builtin, e.level, stream);
                        return;
                    }
                    context_.md.respa_level = e.level;
                    context_.md.respa_loop = e.iloop;
                    LaunchContext ctx{context_, frame_, e.phase, step_idx};
                    ctx.forces_requested = e.forces;
                    ctx.energy_requested = e.energy;
                    ctx.stress_requested = e.stress;
                    ctx.concurrent_force = concurrent_force;
                    ctx.precedence = ahead ? priority : 0;
                    ctx.pair_grid = &pair_grid;
                    ctx.concurrent_projection = concurrent_projection;
                    launch_captured_(*e.component, ctx, e.site, stream, work);
                    if (e.box)
                        publish_box_();
                };
#ifndef ATV_GPU_HIP
                auto projection = projections.begin();
                auto range = force_ranges.begin();
#endif
                for (auto it = segment_.begin(); it != segment_.end(); ++it)
                {
#ifndef ATV_GPU_HIP
                    if (overlap_projections && projection != projections.end() && it == *projection)
                    {
                        graph_capture::Fork fork(stream);
                        launch(*it, false, true);
                        ++it;
                        fork.join([&] { launch(*it, false, true); });
                        ++projection;
                        continue;
                    }
                    if (overlap && range != force_ranges.end() && it == range->begin)
                    {
                        const std::vector<SegmentEntry> entries(range->begin, range->end);
                        for (const auto& e : entries)
                        {
                            if (access(e) == Access::clear)
                                launch(e, true);
                        }
                        // The pair list and its forces come last: the tile
                        // kernel occupies the device as soon as it starts.
                        graph_capture::Fork fork(stream);
                        auto launch_force = [&](const SegmentEntry& e, bool first) {
                            graph_capture::prioritize(stream, first && ahead ? priority : 0, [&] { launch(e, true); });
                        };
                        for (const auto& e : entries)
                        {
                            if (access(e) != Access::force)
                                continue;
                            fork.join([&] { launch_force(e, e.component->force_is_chain()); });
                        }
                        if (ahead && range + 1 == force_ranges.end())
                        {
                            for (const auto& e : preparing)
                                fork.join([&] { launch(e, false, false, &Component::prepare_next_step); });
                        }
                        fork.join([&] {
                            for (const auto& e : entries)
                            {
                                // Every listed force waits for the list.
                                if (access(e) == Access::neighbor_list || access(e) == Access::listed_force)
                                    launch_force(e, access(e) == Access::neighbor_list);
                            }
                        });
                        it = range->end - 1;
                        ++range;
                        continue;
                    }
#endif
                    launch(*it);
                }
            }
            catch (...)
            {
                ring_.abort_capture();
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            ring_.end_capture(graph);
            return graph;
        };
        auto build = [&](Replay& replay) {
            unsigned flags = 0;
#ifndef ATV_GPU_HIP
            if (ahead && priority)
                flags = cudaGraphInstantiateFlagUseNodePriority;
#endif
            replay.ring.build([&](int slot) { return capture(replay, slot); }, flags);
        };
        build(built.selected);
        // Overlap can change the cost of dispatching idle blocks. Try the
        // serial and the forked forces, and those with work put ahead, for
        // each distinct pair grid.
        std::size_t branch_schedules = 1;
#ifndef ATV_GPU_HIP
        if (!force_ranges.empty())
        {
            branch_schedules = 2;
            const bool first = std::ranges::any_of(force_ranges, [&](const ForceRange& range) {
                return std::any_of(range.begin, range.end, [&](const SegmentEntry& e) {
                    return access(e) == Access::neighbor_list ||
                           (access(e) == Access::force && e.component->force_is_chain());
                });
            });
            if (first)
                priority = graph_capture::highest_priority();
            // A launch before the forces has read what the last step prepared.
            for (auto it = segment_.begin(); it != force_ranges.back().begin; ++it)
            {
                if (it->component && it->level < 0 && !it->box && it->component->prepares_next_step() &&
                    std::ranges::none_of(preparing, [&](const auto& e) { return e.component == it->component; }))
                    preparing.push_back(*it);
            }
            if (priority || !preparing.empty())
                branch_schedules = 3;
        }
#endif
        const auto force_schedules = branch_schedules * (pair_grid.available ? 2 : 1);
        auto schedules = force_schedules;
#ifndef ATV_GPU_HIP
        if (!projections.empty())
            schedules *= 2;
#endif
        if (schedules > 1)
        {
            built.trial = std::make_unique<ScheduleTrial>(schedules, !preparing.empty());
            for (std::size_t i = 1; i < schedules; ++i)
            {
                overlap = i % branch_schedules != 0;
                ahead = i % branch_schedules == 2;
                pair_grid.use_estimate = i % force_schedules >= branch_schedules;
                overlap_projections = i >= force_schedules;
                build(built.trial->alternatives[i - 1]);
            }
        }
        found = step_graphs_.emplace(key, std::move(built)).first;
    }
    memo.key = key;
    memo.graph = &found->second;
    launch_step_graph_(found->second, stream);
    segment_.clear();
}

// ── rRESPA ──────────────────────────────────────────────────────────────
//
// The step's events come from `ATV::md::Respa::step_events`, the op levels from
// `respa_op_levels`, as on the CPU. Forces are fixed point, so the level sum is
// exact. A level also stores its energy terms and virial: force kernels
// accumulate into the Frame's scalars, which `force_clear` resets on every
// level. Single GPU: rows never move and there are no ghost atoms to refresh.

namespace
{

/// Number of `SystemScalars` energy terms, `energy` up to `kinetic`.
constexpr int kRespaEnergyTerms =
    static_cast<int>((offsetof(SystemScalars, kinetic) - offsetof(SystemScalars, energy)) / sizeof(double));
constexpr int kRespaScalars = kRespaEnergyTerms + 6;

__global__ void respa_store_scalars_k(const SystemScalars* scalars, double* out)
{
    const int t = threadIdx.x;
    if (t < kRespaEnergyTerms)
    {
        out[t] = (&scalars->energy)[t];
    }
    else if (t < kRespaScalars)
    {
        out[t] = scalars->stress[t - kRespaEnergyTerms];
    }
}

__global__ void respa_sum_scalars_k(SystemScalars* scalars, const double* in, int levels)
{
    const int t = threadIdx.x;
    if (t >= kRespaScalars)
        return;
    double total = 0;
    for (int k = 0; k < levels; ++k)
        total += in[k * kRespaScalars + t];
    if (t < kRespaEnergyTerms)
    {
        (&scalars->energy)[t] = total;
    }
    else
    {
        scalars->stress[t - kRespaEnergyTerms] = total;
    }
}

__global__ void respa_sum_forces_k(fixed_t* f, const fixed_t* in, std::size_t rows, int levels, ForceFault* fault)
{
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows)
        return;
    fixed_t total = in[i];
    for (int k = 1; k < levels; ++k)
    {
        if (!force_codec::sum_fixed(total, in[k * rows + i], total))
        {
            raise_force_fault(fault, ForceFault::kAccumulation, static_cast<int>(i % (rows / 3)));
            return; // Never publish a wrapped sum over the last level.
        }
    }
    f[i] = total;
}

} // namespace

void Backend::compile_respa_()
{
    release_respa_();
    const auto* respa = context_.md.respa;
    if (!respa || !plan_ || plan_->kind != PhaseKind::MD)
        return;
    respa_op_level_ = ATV::md::respa_op_levels(*plan_, *respa);
    respa_events_ = respa->step_events();
    respa_levels_ = respa->levels();
    respa_rows_ = 3 * static_cast<std::size_t>(frame_.capacity());
    const std::size_t nf = respa_levels_ * respa_rows_;
    const std::size_t ne = static_cast<std::size_t>(respa_levels_) * kRespaScalars;
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&respa_f_, nf * sizeof(fixed_t)));
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&respa_e_, ne * sizeof(double)));
    auto* const stream = static_cast<cudaStream_t>(context_.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(respa_f_, 0, nf * sizeof(fixed_t), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(respa_e_, 0, ne * sizeof(double), stream));
}

void Backend::release_respa_() noexcept
{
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

void Backend::run_builtin_(Builtin builtin, int level, cudaStream_t stream)
{
    fixed_t* f = frame_.atoms.fx; // fx|fy|fz: one block of 3 * capacity
    const std::size_t bytes = respa_rows_ * sizeof(fixed_t);
    switch (builtin)
    {
    case Builtin::none:
        return;
    case Builtin::advance_step:
        finish_step_k<<<1, 1, 0, stream>>>(frame_.force_fault, frame_.atoms.tag, device_step_, 0, context_.opt.enabled);
        break;
    case Builtin::respa_load:
        ATV_CUDA_CHECK(cudaMemcpyAsync(f, respa_f_ + level * respa_rows_, bytes, cudaMemcpyDeviceToDevice, stream));
        return;
    case Builtin::respa_store:
        ATV_CUDA_CHECK(cudaMemcpyAsync(respa_f_ + level * respa_rows_, f, bytes, cudaMemcpyDeviceToDevice, stream));
        respa_store_scalars_k<<<1, 32, 0, stream>>>(frame_.scalars, respa_e_ + level * kRespaScalars);
        break;
    case Builtin::respa_sum:
        respa_sum_forces_k<<<static_cast<unsigned>((respa_rows_ + kDefaultBlock - 1) / kDefaultBlock), kDefaultBlock, 0,
                             stream>>>(f, respa_f_, respa_rows_, respa_levels_, frame_.force_fault);
        respa_sum_scalars_k<<<1, 32, 0, stream>>>(frame_.scalars, respa_e_, respa_levels_);
        break;
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Backend::execute_step_respa_(BigInt step_idx, bool graphed)
{
    using P = ATV::md::Phase;
    using K = ATV::md::RespaEvent::Kind;
    walk_begin_(step_idx, graphed);
    const ATV::detail::ScopeExit guard([this, saved = dispatching_] { dispatching_ = saved; });
    dispatching_ = true;
    const auto& plan = *plan_;
    auto walk = [&](P phase, int level, int iloop) { walk_slot_(plan, slot_of(phase), level, iloop, step_idx); };
    for (const auto& e : respa_events_)
    {
        switch (e.kind)
        {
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
            // At level 0 the neighbor list republishes the drifted positions
            // the pair kernels read.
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

void Backend::run(BigInt n_steps)
{
    for (BigInt s = 0; s < n_steps; ++s)
        step(s);
}

void Backend::destroy_components()
{
    forget_graphs_();
    release_respa_();
    // Every captured frame is consumed by live consumers before any of them
    // is destroyed (synchronizes the compute stream — teardown). A consumer
    // failure stays pending for retrieve().
    capture_.stop();
    DestroyContext ctx{context_, frame_};
    lifecycle_.destroy_all([&](Component& c) { c.destroy(ctx); });
}

void Backend::retrieve(cpu::Frame& frame, bool copy_forces)
{
    const nvtx::Range range(nvtx_retrieve_, ProfileCategory::output);
    sync();
    // The sanctioned end-of-run point: every interval is complete.
    ring_.harvest_all();
    ring_.collect_counters(static_cast<cudaStream_t>(context_.stream));
    close_profiled_loop_();
    cuda::to_cpu(frame_, frame, copy_forces);
    // A device cell writer can change the next run's launch geometry
    // without a caller edit. Refresh it from the existing download before
    // checkpointing and retire segments that baked the old dimensions.
    if (update_host_box(context_.host_box, frame, general_cell_))
        forget_graphs_();
    // Charges a component assigned are a result, also where the caller's
    // Frame had none (`cpu::Column::unset`).
    if (plan_ && frame_.atoms.charge &&
        std::ranges::any_of(plan_->components(), [](const Component* c) { return c->updates_owned_charges(); }))
        (void)frame.span(kAtom_charge);
    input_snapshot_.capture(frame, device_input);
    inputs_dirty_ = identity_dirty_ = false;
    // Normal completion: every captured frame is consumed before run()
    // reports success, and a consumer failure fails the run here (once).
    std::exception_ptr failed;
    try
    {
        capture_.drain(/*raise=*/true);
    }
    catch (...)
    {
        failed = std::current_exception();
    }
    // End-of-run checks. Every component is asked; the first failure is
    // rethrown after. A backend driven without a loaded plan has no
    // components to ask.
    if (plan_ == nullptr)
    {
        if (failed)
            std::rethrow_exception(failed);
        return;
    }
    // Resident children stage history on the stream. Accept it only after
    // all retrieval checks pass, borrowing Evaluate's outer scope if present.
    EvaluationTransaction::Scope evaluation(evaluation_);
    for (auto* component : plan_->components())
    {
        try
        {
            component->on_retrieve({context_, frame_});
        }
        catch (...)
        {
            if (!failed)
                failed = std::current_exception();
        }
    }
    if (failed)
        std::rethrow_exception(failed);
    evaluation.accept();
}

InputChange Backend::validate_inputs(const cpu::Frame& frame) const
{
    // Also for an unchanged Frame: a component may have been added since.
    check_frame_(frame);
    auto changes = input_snapshot_.changes(frame, device_input);
    if (identity_dirty_ || frame.nlocal() != frame_.n_atoms())
        changes |= InputChange::Identity;
    if (changes == InputChange::None && !inputs_dirty_)
        return changes;
    // Preflight the complete plan before touching device state or any cache.
    // A retry restores numeric inputs even if the caller returned to the last
    // checkpoint; that restoration is not a newly edited charge/identity.
    const auto invalidation = inputs_dirty_ ? changes | InputChange::Geometry | InputChange::Cell : changes;
    for (auto* component : plan_->components())
    {
        if (!component->supports_input_changes(invalidation))
        {
            throw std::invalid_argument("CUDA component '" + component->name() +
                                        "' does not support these input changes; its input-derived "
                                        "caches require a new run object");
        }
    }
    return changes;
}

void Backend::refresh_inputs(const cpu::Frame& frame)
{
    const auto changes = validate_inputs(frame);
    if (changes == InputChange::None && !inputs_dirty_)
        return;
    const auto invalidation = inputs_dirty_ ? changes | InputChange::Geometry | InputChange::Cell : changes;
    sync();
    const bool restore_all = inputs_dirty_;
    mark_inputs_dirty();
    if (has_input_change(changes, InputChange::Identity))
    {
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
    }
    else
    {
        auto upload = changes;
        if (restore_all)
            upload |= InputChange::Geometry | InputChange::Velocity | InputChange::Charge | InputChange::Cell;
        cuda::update_inputs(frame, frame_, upload);
    }
    update_host_box(context_.host_box, frame, general_cell_);
    publish_box_();
    publish_dof_(frame);
    // A reported scientific force fault belongs to the discarded evaluation.
    // Reset it only at an explicit input/retry boundary, never during a step.
    const ForceFault clean_fault{};
    ATV_CUDA_CHECK(cudaMemcpy(frame_.force_fault, &clean_fault, sizeof(clean_fault), cudaMemcpyHostToDevice));
    forget_fault_();
    forget_graphs_();
    for (auto* component : plan_->components())
        component->invalidate_inputs(invalidation, {context_, frame_});
}

void Backend::sync()
{
    ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(context_.stream)));
    ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(context_.defer_stream)));
    // Every closed interval is complete now; one still open (a launch in
    // flight on this thread) stays pending.
    ring_.harvest_ready();
}

void Backend::shutdown()
{
    std::exception_ptr failure;
    auto cleanup = [&](auto&& operation) {
        try
        {
            operation();
        }
        catch (...)
        {
            // Only the first failure can be rethrown.
            if (failure)
            {
                ATV::detail::log_dropped_exception("cuda::Backend");
            }
            else
            {
                failure = std::current_exception();
            }
        }
    };
    if (!lifecycle_.empty())
    {
        // Drain both streams even when one reports an asynchronous error.
        cleanup([&] { ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(context_.stream))); });
        cleanup([&] { ATV_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(context_.defer_stream))); });
        capture_.stop();
        DestroyContext ctx{context_, frame_};
        lifecycle_.destroy_all([&](Component& component) { cleanup([&] { component.destroy(ctx); }); });
    }
    // Pinned slots and device words go while the streams still exist.
    capture_.release();
    cleanup([&] { ring_.harvest_all(); });
    ring_.shutdown();
    if (context_.host_box.resident)
        cleanup([&] { ATV_CUDA_CHECK(cudaFree(const_cast<Box*>(context_.host_box.resident))); });
    cuda::destroy(frame_);
    frame_ = {};
    auto* main = static_cast<cudaStream_t>(context_.stream);
    auto* defer = static_cast<cudaStream_t>(context_.defer_stream);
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
#ifdef ATV_HAS_PATH
template class Driver<path::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_VIB
template class Driver<vib::Phase, cuda::device_tag>;
#endif
template class Driver<scf::Phase, cuda::device_tag>;
#ifdef ATV_HAS_HF
template class Driver<cc::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_PW
template class Driver<pw::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_GPW
template class Driver<gpw::Phase, cuda::device_tag>;
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
template class Driver<nddo::Phase, cuda::device_tag>;
template class Driver<scc::Phase, cuda::device_tag>;
#endif

} // namespace ATV
