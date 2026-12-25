/// @file cpu/driver/runtime.cpp
/// @brief cpu::Runtime implementation. Plan dispatch + component lifecycle;
///        DD / device / analysis state lives in the composed sub-runtimes.
// Communication/sort scheduling follows LAMMPS src/verlet.cpp,
// a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b. Copyright (2003) Sandia
// Corporation. Under Contract DE-AC04-94AL85000, the U.S. Government retains
// certain rights. Distributed under the GNU General Public License.

#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/component/recorder.h"

#include "atomiverse/core/log.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver_node.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/frame/pbc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#endif
namespace ATV {
namespace cpu {

namespace {

std::int64_t steady_ns(std::chrono::steady_clock::time_point t) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               t.time_since_epoch())
        .count();
}

/// @brief Time one launch or Runtime call into its profile site, as the
///        running site (scope parent). Below `components`, or without a
///        site, it only calls `fn`.
template <typename Fn>
inline void timed(Profile& profile, SiteId site, Fn&& fn) {
    if (profile.level() < ProfileLevel::components || site == kNoSite) {
        fn();
        return;
    }
    struct Active {
        Profile& profile;
        SiteId saved;
        ~Active() { profile.set_active(saved); }
    } active{profile, profile.active()};
    profile.set_active(site);
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    profile.record(site, std::chrono::duration<double>(t1 - t0).count());
    if (profile.level() >= ProfileLevel::trace)
        profile.trace(site, profile.step(),
                      steady_ns(t0) - profile.trace_origin_ns(),
                      steady_ns(t1) - profile.trace_origin_ns());
}

/// LAMMPS `Neighbor::check_distance` ends in an
/// `MPI_Allreduce(&flag, &flagall, 1, MPI_INT, MPI_MAX, world)`
/// (`src/neighbor.cpp`): the reneighbour decision is collective, because
/// the displacement trigger is a per-rank quantity. A rank-local flag
/// deadlocks the step — the ranks that decided `true` enter
/// exchange/borders while the rest post the refresh pattern, and the two
/// message shapes never match.
void sync_reneighbor_flag(cpu::Context& context) {
#ifdef ATV_HAS_MPI
    if (context.mpi_size <= 1 || context.md.dd == nullptr
        || context.md.dd->cart_comm == MPI_COMM_NULL)
        return;
    int flag = context.md.reneighbor ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MAX,
                  context.md.dd->cart_comm);
    context.md.reneighbor = (flag != 0);
#else
    (void)context;
#endif
}

/// @brief The one force slot a linear (non-Verlet) physical plan wraps in
///        LAMMPS `Min::energy_force` communication, or -1 for none.
///
/// Every classical force kernel reads raw Cartesian differences to explicit
/// periodic image rows, so any plan that evaluates such a kernel needs the
/// halo around its force slot. A finite-difference Hessian/phonon pass is the
/// same single-point evaluation as `Evaluate`, repeated per displacement.
int linear_force_slot(PhaseKind kind) {
    switch (kind) {
    case PhaseKind::Evaluate:
        return ATV::slot_of(ATV::evaluate::Phase::evaluate);
    case PhaseKind::Minimizer:
        return ATV::slot_of(ATV::minimizer::Phase::force);
    case PhaseKind::Sampling:
        return ATV::slot_of(ATV::sampling::Phase::energy);
    case PhaseKind::Vib:
        return ATV::slot_of(ATV::vib::Phase::force);
    default:
        return -1;
    }
}

} // namespace

Runtime::Runtime() = default;
Runtime::~Runtime() { shutdown(); } // idempotent; releases cart_comm + capture
Runtime::Runtime(Runtime&&) noexcept = default;
Runtime& Runtime::operator=(Runtime&&) noexcept = default;

void Runtime::init() {
    failed_ = false;
    // Device: OpenMP thread configuration (+ NUMA-bind warning).
    device_.configure_threads(context_);

#ifdef ATV_HAS_MPI
    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (mpi_initialized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &context_.mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &context_.mpi_size);
    }
#endif

    // Rank-aware logging auto-init: gates console to rank 0 and honors ATV_LOG_*
    // env knobs. Skipped if the application already called `ATV::log_init(...)`.
    if (!ATV::log_initialized()) {
        LogConfig lc;
        lc.mpi_rank = context_.mpi_rank;
        lc.mpi_size = context_.mpi_size;
        ATV::log_init(lc);
    }

#ifdef ATV_HAS_MPI
    ATV_INFO("CPU runtime initialized: {} threads, MPI rank {}/{}",
             context_.n_threads, context_.mpi_rank, context_.mpi_size);
#else
    ATV_INFO("CPU runtime initialized: {} threads", context_.n_threads);
#endif

    // Device: publish the profile.
    device_.publish_profile(context_);

    // Publish the Runtime. A node reached through a LaunchContext asks the
    // Runtime here to run its own Plan — this is what lets a sub-driver nest.
    context_.exec.runtime = this;
    context_.exec.evaluation_transaction = &evaluation_history_;

    // Communication: allocate + publish the DomainDecomposition; build topology.
    domain_.allocate(context_);

    // Asynchronous: publish the shared capture buffer (allocated when the
    // first run starts with consumers subscribed).
    context_.capture.buffer = capture_.get();
    capture_->reset_stats();

    // Threaded force kernels share these per-thread accumulators; every slot
    // walk below ends in flush_chunk_forces_().
    context_.md.chunk_forces = chunk_forces_.get();
}

void Runtime::set_frame(cpu::Frame& frame) {
    bool needs_tag_index = false;
    if (plan_) {
        for (const auto* component : plan_->components()) {
            if (multi_rank_dd(context_) && component->requires_full_frame())
                throw std::runtime_error(
                    component->name()
                    + ": requires a complete Frame; use "
                      "set_serial_on_replica() "
                      "before build, or run without spatial decomposition");
            needs_tag_index |= component->requires_tag_index();
        }
    }
    if (plan_ && plan_->requires_full_frame && multi_rank_dd(context_))
        throw std::runtime_error("driver requires a complete Frame; use "
                                 "set_serial_on_replica() before build");
    domain_.bind_frame(frame, context_, needs_tag_index);
    frame_ = &frame;
    input_snapshot_.clear();
    input_changes_pending_ = InputChange::None;
    forces_ready_ = false;
}

InputChange Runtime::refresh_external_inputs() {
    // Like the Verlet neighbor decision, an owned-row edit is rank-local but
    // entering force/halo preparation must be collective. Full molecular
    // replicas have no spatial communicator and keep the local path.
    unsigned flags[2] = {static_cast<unsigned>(input_changes_pending_), 0};
    std::exception_ptr failure;
    const auto agree = [&] {
#ifdef ATV_HAS_MPI
        const auto* dd = context_.md.dd;
        if (context_.mpi_size > 1 && dd && dd->cart_comm != MPI_COMM_NULL)
            MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_UNSIGNED, MPI_BOR,
                          dd->cart_comm);
#endif
    };
    const auto reject = [&](const char* stage) {
        if (!flags[1])
            return;
        if (failure)
            std::rethrow_exception(failure);
        throw std::runtime_error(
            std::string("Runtime input refresh: a spatial peer failed ")
            + stage);
    };
    try {
        flags[0] |= static_cast<unsigned>(
            input_snapshot_.changes(*frame_, FrameInputSnapshot::state_input));
    } catch (...) {
        failure = std::current_exception();
        flags[1] = 1;
    }
    agree();
    reject("input comparison");
    const auto changes = static_cast<InputChange>(flags[0]);
    if (changes == InputChange::None)
        return changes;

    std::vector<cpu::Component*> components;
    try {
        components = plan_->components();
        for (const auto* component : components)
            if (!component->supports_input_changes(changes))
                throw std::runtime_error(component->name()
                                         + ": cannot refresh changed input "
                                           "identity/topology; end this "
                                           "run before replacing its inputs");
    } catch (...) {
        failure = std::current_exception();
        flags[1] = 1;
    }
    agree();
    reject("input preflight");

    // Retain the invalidation intent until a successful run checkpoints inputs.
    // A later hook may throw after an earlier consumer changed its cache; even
    // restoring the old host values must then refresh those consumers again.
    input_changes_pending_ |= changes;
    try {
        // Readers must finish before mappings or row extents are refreshed.
        // Input hooks update local owned caches; force/halo collectives start
        // only after every rank has completed this boundary successfully.
        // A consumer failure stays pending for the end-of-run drain.
        capture_->drain(/*raise=*/false);
        if (has_input_change(changes, InputChange::Identity))
            capture_->invalidate(); // re-laid out for the new population
        forces_ready_ = false;
        contracts_ready_ = false;
        verlet_setup_done_ = false;
        if (has_input_change(changes, InputChange::Identity)) {
            bool need_tags = frame_->has_bonded();
            for (const auto* component : components)
                need_tags |= component->requires_tag_index();
            frame_->set_nghost(0);
            domain_.bind_frame(*frame_, context_, need_tags);
            if (need_tags)
                frame_->rebuild_tag_index(0, frame_->nlocal());
        }
        for (auto* component : components)
            component->invalidate_inputs(changes, {context_, *frame_});
    } catch (...) {
        failure = std::current_exception();
        flags[1] = 1;
    }
    agree();
    reject("cache invalidation");
    return changes;
}

void Runtime::checkpoint_inputs() {
    input_snapshot_.capture(*frame_, FrameInputSnapshot::state_input);
    input_changes_pending_ = InputChange::None;
}

void Runtime::load(const Plan<cpu::Component>& plan, BigInt step_idx) {
    plan_ = &plan;
    if (components_built_)
        refresh_plan_(step_idx);
}

void Runtime::adopt_dd(std::unique_ptr<md::mpi::DomainDecomposition> dd) {
    domain_.adopt(std::move(dd), context_);
}

std::unique_ptr<md::mpi::DomainDecomposition> Runtime::release_dd() {
    return domain_.release(context_);
}

void Runtime::build_components() {
    evaluation_history_.reserve(plan_->components().size());
    try {
        build_plan(*plan_);
    } catch (...) {
        if (driver_owned_)
            unwind_failed_run();
        throw;
    }
    try {
        refresh_plan_();
        components_built_ = true;
    } catch (...) {
        if (driver_owned_)
            unwind_failed_run();
        else
            destroy_plan(*plan_);
        throw;
    }
}

void Runtime::refresh_plan_(BigInt step_idx) {
    contracts_ready_ = false;
    std::vector<StageSlot<cpu::Component>> force_bindings;
    if (plan_->kind == PhaseKind::MD) {
        for (int phase = slot_of(ATV::md::Phase::pre_force);
             phase <= slot_of(ATV::md::Phase::post_force); ++phase)
            force_bindings.push_back(plan_->slots[phase]);
    }
    if (force_bindings != force_bindings_)
        forces_ready_ = false;
    force_bindings_ = std::move(force_bindings);
    capture_->drain(/*raise=*/false);
    // One profile site per op (node / phase / declared category / name) and
    // the op names, precomputed so the hot step loop never asks a component
    // for its name or category (both are build-time facts).
    Profile& profile = device_.profile();
    const std::string node = plan_->node_name();
    op_handle_.assign(plan_->slots.size(), {});
    for (std::size_t s = 0; s < plan_->slots.size(); ++s) {
        auto& slot = plan_->slots[s];
        op_handle_[s].reserve(slot.ops.size());
        for (auto& op : slot.ops)
            op_handle_[s].push_back(profile.register_site(
                ProfileKey{node, plan_->phase_name(slot.phase),
                           op.component->profile_category(),
                           op.component->name(), ""},
                op.component));
    }
    ATV_INFO("all components built");
    // Runtime-driven communication is the LAMMPS Comm section: without its
    // own sites the breakdown under-reports Comm by the whole halo.
    const auto runtime_site = [&](const char* name, ProfileCategory category) {
        return profile.register_site(
            ProfileKey{node, "runtime", category, name, ""});
    };
    comm_handle_fwd_ = runtime_site("comm_forward", ProfileCategory::comm);
    comm_handle_exch_ = runtime_site("comm_exchange", ProfileCategory::comm);
    comm_handle_bord_ = runtime_site("comm_borders", ProfileCategory::comm);
    comm_handle_rev_ = runtime_site("comm_reverse", ProfileCategory::comm);
    // The threaded force kernels' chunk buffers, reduced after each slot.
    flush_handle_ = runtime_site("flush_forces", ProfileCategory::other);
    cache_verlet_comm_();
    compile_respa_();
    // The fold changed: CommBrick compiled its border/forward/reverse wires
    // from the previous `ctx.md.ghost` and caches them until told otherwise.
    // A nested physical child or a live-mounted style that declares a new
    // ghost column (a Coulomb style's charge) would otherwise read rows the
    // halo never filled, silently.
    comm_contract_stale_ = true;
    // The schema is now folded; hold the Frame to it before anything runs.
    // Iron law 4, applied once for the whole component set instead of each
    // component remembering to check its own fields.
    if (frame_ != nullptr) {
        check_ghosts(verlet_.ghost, *frame_, "driver build");
    }
    verlet_setup_done_ = false;
    if (plan_
        && (plan_->kind == PhaseKind::MD || plan_->kind == PhaseKind::Evaluate
            || plan_->kind == PhaseKind::Minimizer
            || plan_->kind == PhaseKind::Vib))
        setup_verlet_comm_(step_idx);
    contracts_ready_ = true;
}

void Runtime::launch_op_(std::size_t s, std::size_t o, BigInt step_idx) {
    DispatchScope dispatch(this);
    auto& slot = plan_->slots[s];
    auto& op = slot.ops[o];
    const int saved_slot = active_slot_;
    struct RestoreSlot {
        int& slot;
        int saved;
        bool& pipeline;
        bool saved_pipeline;
        ~RestoreSlot() {
            slot = saved;
            pipeline = saved_pipeline;
        }
    } restore_slot{active_slot_, saved_slot, physical_pipeline_active_,
                   physical_pipeline_active_};
    active_slot_ = static_cast<int>(s);
    physical_pipeline_active_ |=
        plan_->kind == PhaseKind::Evaluate
        || plan_->kind == PhaseKind::Minimizer || plan_->kind == PhaseKind::Vib
        || (plan_->kind == PhaseKind::MD
            && active_slot_ != slot_of(ATV::md::Phase::end_of_step));
    if (op.frequency > 0 && step_idx % op.frequency != op.frequency_phase)
        return;
    LaunchContext ctx{context_,
                      *frame_,
                      slot.phase,
                      step_idx,
                      /*forces_requested=*/slot.forces_requested
                          && context_.exec.forces_requested,
                      slot.stress_requested && context_.exec.stress_requested};
    const auto saved_window = frame_->resolution_window();
    struct RestoreWindow {
        Frame& frame;
        ResolutionWindow saved;
        ~RestoreWindow() { frame.restore_resolution_window(saved); }
    } restore{*frame_, saved_window};
    frame_->begin_resolution_window(kResolveBudgetPerLaunch);
    const bool have_handles = s < op_handle_.size() && o < op_handle_[s].size();
    timed(device_.profile(), have_handles ? op_handle_[s][o] : kNoSite,
          [&] { op.component->launch(ctx); });
    end_window_(op.component);
}

void Runtime::end_window_(const cpu::Component* component) const {
    const ResolutionWindow window = frame_->resolution_window();
    if (window.count <= window.budget) {
        frame_->end_resolution_window(nullptr);
        return;
    }
    frame_->end_resolution_window(component ? component->name().c_str()
                                            : nullptr);
}

void Runtime::walk_slot_(int phase, BigInt step_idx, bool skip_engine,
                         int respa_level) {
    if (plan_ == nullptr || phase < 0
        || static_cast<std::size_t>(phase) >= plan_->slots.size())
        return;
    const std::size_t s = static_cast<std::size_t>(phase);
    auto& slot = plan_->slots[s];
    for (std::size_t o = 0; o < slot.ops.size(); ++o) {
        if (skip_engine && slot.ops[o].component
            && slot.ops[o].component->verlet_engine())
            continue;
        if (respa_level >= 0 && s < respa_op_level_.size()) {
            const int level = respa_op_level_[s][o];
            if (level >= 0 && level != respa_level)
                continue;
        }
        launch_op_(s, o, step_idx);
    }
    flush_chunk_forces_();
}

void Runtime::launch_engine_(cpu::Component* c, int slot, int op, int phase,
                             BigInt step_idx) {
    if (c == nullptr)
        return;
    LaunchContext ctx{context_, *frame_, phase, step_idx,
                      /*forces_requested=*/true};
    if (plan_ && slot >= 0
        && static_cast<std::size_t>(slot) < plan_->slots.size()) {
        const auto& sl = plan_->slots[static_cast<std::size_t>(slot)];
        ctx.forces_requested =
            sl.forces_requested && context_.exec.forces_requested;
        ctx.stress_requested =
            sl.stress_requested && context_.exec.stress_requested;
    }
    const auto saved_window = frame_->resolution_window();
    struct RestoreWindow {
        Frame& frame;
        ResolutionWindow saved;
        ~RestoreWindow() { frame.restore_resolution_window(saved); }
    } restore{*frame_, saved_window};
    frame_->begin_resolution_window(kResolveBudgetPerLaunch);
    const bool have_handles =
        slot >= 0 && op >= 0 && op_handle_.size() == plan_->slots.size()
        && static_cast<std::size_t>(slot) < op_handle_.size()
        && static_cast<std::size_t>(op)
               < op_handle_[static_cast<std::size_t>(slot)].size();
    const auto s = static_cast<std::size_t>(slot);
    const auto o = static_cast<std::size_t>(op);
    timed(device_.profile(), have_handles ? op_handle_[s][o] : kNoSite,
          [&] { c->launch(ctx); });
    end_window_(c);
    flush_chunk_forces_();
}

void Runtime::cache_verlet_comm_() {
    verlet_ = {};
    context_.md.pair_list = nullptr;
    context_.md.full_pair_list = nullptr;
    context_.md.atom_sort = nullptr;
    if (plan_ == nullptr)
        return;
    // The halo's own product comes first, so it keeps the leading wire
    // positions no matter which components are mounted.
    verlet_.ghost.declare(base_fields::kEngine);
    context_.md.ghost = &verlet_.ghost;
    for (std::size_t s = 0; s < plan_->slots.size(); ++s) {
        const auto& slot = plan_->slots[s];
        for (std::size_t o = 0; o < slot.ops.size(); ++o) {
            cpu::Component* c = slot.ops[o].component;
            if (c == nullptr)
                continue;
            if (cpu::NeighborProvider* np = c->neighbor_provider()) {
                if (verlet_.neighbor_comp == c)
                    continue;
                if (verlet_.neighbor_comp)
                    throw std::runtime_error(
                        "runtime plan has multiple NeighborProvider owners");
                (void)np->validated_skin();
                verlet_.neighbor = np;
                verlet_.neighbor_comp = c;
                verlet_.neighbor_slot = static_cast<int>(s);
                verlet_.neighbor_op = static_cast<int>(o);
            }
        }
    }
    auto active_components = plan_->components();
    std::unordered_set<cpu::Component*> seen(active_components.begin(),
                                             active_components.end());
    for (std::size_t i = 0; i < active_components.size(); ++i) {
        auto* node = active_components[i]->nested_node();
        const auto* child = node ? node->execution_plan() : nullptr;
        if (!child || child->kind == PhaseKind::MD
            || child->kind == PhaseKind::Evaluate
            || child->kind == PhaseKind::Minimizer
            || child->kind == PhaseKind::Sampling
            || child->kind == PhaseKind::Vib)
            continue;
        for (auto* component : child->components())
            if (seen.insert(component).second)
                active_components.push_back(component);
    }
    bool want_half = false, want_full = false, want_ghost_rows = false;
    for (const auto* c : active_components) {
        if (const auto* consumer = c->as_neighbor_consumer()) {
            if (verlet_.neighbor)
                verlet_.neighbor->validate_coverage(
                    *consumer, verlet_.neighbor_comp->name(), c->name());
            if (consumer->requires_ghost_neighbor_rows()
                && consumer->neighbor_list_mode() != NeighborListMode::Full)
                throw std::runtime_error(
                    "ghost-centred half neighbour lists are not supported");
            want_ghost_rows |= consumer->requires_ghost_neighbor_rows();
            want_half |=
                consumer->neighbor_list_mode() == NeighborListMode::Half;
            want_full |=
                consumer->neighbor_list_mode() == NeighborListMode::Full;
        }
    }
    for (auto* c : active_components)
        if (auto* provider = c->neighbor_provider())
            provider->configure_lists(want_half || !want_full, want_full,
                                      want_ghost_rows);
    // Preserve Plan order; pointers serve only to deduplicate identities.
    for (const auto* c : active_components) {
        verlet_.ghost.declare(c->declare_ghosts());
        if (const auto* nc = c->as_neighbor_consumer()) {
            const double halo = nc->halo_cutoff();
            if (!std::isfinite(halo) || halo < 0)
                throw std::runtime_error(c->name() + ": invalid halo cutoff");
            verlet_.consumer_halo_cutoff =
                std::max(verlet_.consumer_halo_cutoff, halo);
        }
        if (const auto* np = c->as_neighbor_provider())
            verlet_.provider_reach =
                std::max(verlet_.provider_reach,
                         static_cast<double>(np->neighbor_reach()));
    }
}

void Runtime::apply_ghost_cutoff_() {
    if (verlet_.neighbor)
        verlet_.neighbor->activate(context_);
    // A wider coordinate dependency needs the same relative-displacement
    // margin as the neighbor list, not a fixed percentage of its radius.
    const double skin =
        verlet_.neighbor ? verlet_.neighbor->validated_skin() : 0;
    context_.md.neighbor_skin = skin;
    cpu::Comm* comm = context_.md.comm;
    if (!comm)
        return;
    const double reach =
        std::max(verlet_.provider_reach, verlet_.consumer_halo_cutoff + skin);
    comm->set_ghost_cutoff(reach);
}

bool Runtime::is_linear_force_slot_(int slot) const {
    return plan_ != nullptr && slot >= 0
           && slot == linear_force_slot(plan_->kind);
}

bool Runtime::force_slot_trial_invariant_() const {
    const int force_slot = plan_ ? linear_force_slot(plan_->kind) : -1;
    if (force_slot < 0)
        return false;
    for (const auto& slot : plan_->slots) {
        if (slot.phase != force_slot)
            continue;
        for (const auto& op : slot.ops) {
            // The neighbor engine is driven by run_slot_/step_linear_ itself.
            if (op.component && op.component->verlet_engine())
                continue;
            if (!op.component || !op.component->trial_invariant())
                return false;
        }
    }
    return true;
}

void Runtime::flush_chunk_forces_() {
    if (chunk_forces_) // null in a moved-from Runtime
        timed(device_.profile(), flush_handle_,
              [&] { chunk_forces_->flush(); });
}

void Runtime::comm_refresh_(int slot, int step) {
    apply_ghost_cutoff_();
    cpu::Comm* comm = context_.md.comm;
    if (!comm)
        return;
    LaunchContext comm_ctx{context_, *frame_, slot, step,
                           /*forces_requested=*/true};
    timed(device_.profile(), comm_handle_fwd_,
          [&] { comm->forward_comm(comm_ctx); });
}

void Runtime::decide_neighbor_() {
    // Without a provider nothing can judge the Verlet skin, so every step
    // migrates and rebuilds its ghosts (the conservative default of
    // `NeighborProvider::decide_reneighbor`); a bonded-only or electronic
    // force on several ranks still needs migration and a fresh halo.
    // MC proposals/rollbacks are discontinuous changes, not MD drift. Their
    // energy phase always rebuilds, independent of the MD delay/every cadence.
    // LAMMPS Min::init drops delay/every/check for a minimization; only an MD
    // plan runs the cadence.
    const bool md_cadence = plan_ && plan_->kind == PhaseKind::MD;
    // LAMMPS Neighbor::decide: a fix's next_reneighbor is honoured before
    // the delay/every/check cadence (src/neighbor.cpp, SHA e8c4c278a8).
    const bool requested = context_.md.reneighbor_requested;
    context_.md.reneighbor_requested = false;
    context_.md.reneighbor =
        requested || !verlet_.neighbor
        || (plan_ && plan_->kind == PhaseKind::Sampling)
        || verlet_.neighbor->decide_reneighbor(context_, *frame_, md_cadence);
    sync_reneighbor_flag(context_);
}

void Runtime::comm_rebuild_(int exchange_slot, int borders_slot, BigInt step) {
    LaunchContext comm_ctx{context_, *frame_, exchange_slot, step,
                           /*forces_requested=*/true};
    // The caller may mutate Frame::box between continuable runs. Refresh
    // fractional/Cartesian slab bounds at the same boundary as the halo,
    // including orthorhombic-to-triclinic transitions.
    if (context_.md.dd)
        context_.md.dd->compute_sublo_subhi(frame_->box);
    // LAMMPS Domain::pbc before Comm::exchange (src/verlet.cpp,
    // a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b). Copyright (2003)
    // Sandia Corporation. GPL-2.0-only. Migration and explicit periodic
    // ghost construction require owned rows in the primary cell. CellList
    // then bins Cartesian owner/image rows without applying another image.
    // Without either consumer, preserve molecular cluster coordinates.
    // Line-search trials retain the optimizer's coordinates.
    if (!context_.opt.line_search_trial
        && (multi_rank_dd(context_) || verlet_.neighbor_comp != nullptr))
        md::wrap_owned(*frame_, owned_count(comm_ctx));
    apply_ghost_cutoff_();
    cpu::Comm* comm = context_.md.comm;
    Profile& reg = device_.profile();
    if (comm && comm_contract_stale_) {
        // Recompile the wires off the current fold before the first exchange
        // that will use them; the ghost shell below is rebuilt from scratch.
        comm->setup(comm_ctx);
        comm_contract_stale_ = false;
    }
    if (comm)
        timed(reg, comm_handle_exch_, [&] { comm->exchange(comm_ctx); });
    // LAMMPS Verlet::run: exchange -> atom->sort -> borders -> neighbor.
    // Sorting owns no communication policy; every rank count follows this
    // one boundary, before borders replaces all row-indexed send lists.
    if (auto* sort = context_.md.atom_sort) {
        sort->step = step;
        if (sort->due()) {
            if (md::sort_owned_atoms(
                    *frame_, frame_->nlocal(),
                    sort->resolved_binsize(verlet_.provider_reach)))
                md::notify_sorted(context_.md.dd, *frame_, nullptr);
            sort->mark_sorted();
        }
    }
    comm_ctx.stage = borders_slot;
    if (comm)
        timed(reg, comm_handle_bord_, [&] { comm->borders(comm_ctx); });
}

void Runtime::comm_before_force_(int slot, BigInt step_idx) {
    if (!context_.md.reneighbor) {
        comm_refresh_(slot, step_idx);
        return;
    }
    comm_rebuild_(slot, slot, step_idx);
    if (verlet_.neighbor_comp && plan_ != nullptr && verlet_.neighbor_slot >= 0
        && static_cast<std::size_t>(verlet_.neighbor_slot)
               < plan_->slots.size()) {
        const auto& nslot =
            plan_->slots[static_cast<std::size_t>(verlet_.neighbor_slot)];
        launch_engine_(verlet_.neighbor_comp, verlet_.neighbor_slot,
                       verlet_.neighbor_op, nslot.phase, step_idx);
    }
}

void Runtime::comm_after_force_(int slot, BigInt step_idx) {
    flush_chunk_forces_();
    cpu::Comm* comm = context_.md.comm;
    if (!comm)
        return;
    Profile& reg = device_.profile();
    LaunchContext comm_ctx{context_, *frame_, slot, step_idx,
                           /*forces_requested=*/true};
    timed(reg, comm_handle_rev_, [&] { comm->reverse_comm(comm_ctx); });
}

void Runtime::setup_verlet_comm_(BigInt step_idx) {
    // LAMMPS Verlet::setup (src/verlet.cpp): pbc + exchange + borders +
    // neighbor->build before the run loop, on every rank count, so the first
    // force sees wrapped owned rows and the first nflag==0 step can
    // forward_comm. Copyright (2003) Sandia Corporation. GPL-2.0-only.
    if (verlet_setup_done_)
        return;
    // Setup is outside the measured step loop: keep the level and the
    // accumulated samples, including when initialization throws.
    Profile::Suspension suspend_profile(device_.profile());
    context_.md.reneighbor = true;
    comm_rebuild_(ATV::slot_of(ATV::md::Phase::pre_exchange),
                  ATV::slot_of(ATV::md::Phase::pre_neighbor), step_idx);
    if (verlet_.neighbor_comp) {
        launch_engine_(verlet_.neighbor_comp, verlet_.neighbor_slot,
                       verlet_.neighbor_op,
                       ATV::slot_of(ATV::md::Phase::neighbor), step_idx);
    }
    verlet_setup_done_ = true;
}

void Runtime::step_linear_(BigInt step_idx) {
    const int force_slot = plan_ ? linear_force_slot(plan_->kind) : -1;
    const bool wrap = force_slot >= 0;
    if (!wrap) {
        for (std::size_t s = 0; s < plan_->slots.size(); ++s) {
            if (plan_->slots[s].ops.empty())
                continue;
            for (std::size_t o = 0; o < plan_->slots[s].ops.size(); ++o)
                launch_op_(s, o, step_idx);
            flush_chunk_forces_();
        }
        return;
    }

    // LAMMPS Min::energy_force (src/min.cpp): nflag XOR on comm around
    // the force evaluation; reverse_comm if newton. GPL-2.0-only.

    // Trial-force reuse (see OptimizeServices::forces_current): published per
    // step for THIS plan and put back on exit, so a nested linear plan run
    // from inside a trial cannot leak its answer into the enclosing step.
    struct RestoreReuse {
        OptimizeServices& opt;
        bool reusable, current;
        ~RestoreReuse() {
            opt.trial_forces_reusable = reusable;
            opt.forces_current = current;
        }
    } restore_reuse{context_.opt, context_.opt.trial_forces_reusable,
                    context_.opt.forces_current};
    context_.opt.trial_forces_reusable =
        plan_->kind == PhaseKind::Minimizer && force_slot_trial_invariant_();
    context_.opt.forces_current = false;

    for (std::size_t s = 0; s < plan_->slots.size(); ++s) {
        if (static_cast<int>(s) == force_slot && context_.opt.forces_current) {
            // The optimizer committed the geometry its last line-search trial
            // evaluated, through this same force slot (run_slot_: neighbor
            // decision, halo, every op, reverse comm). Replaying it would
            // reproduce the frame bit for bit.
            context_.opt.forces_current = false;
            continue;
        }
        if (static_cast<int>(s) == force_slot) {
            decide_neighbor_();
            comm_before_force_(force_slot, step_idx);
        }
        walk_slot_(static_cast<int>(s), step_idx, /*skip_engine=*/true);
        if (static_cast<int>(s) == force_slot)
            comm_after_force_(force_slot, step_idx);
    }
}

void Runtime::step_verlet_(BigInt step_idx) {
    // Structural copy of LAMMPS Verlet::run (src/verlet.cpp) communication
    // block on ctx.md.comm: nflag = neighbor->decide(); if 0: forward_comm;
    // else exchange + borders + neighbor->build; reverse_comm if newton.
    // Copyright (2003) Sandia Corporation. GPL-2.0-only.
    using P = ATV::md::Phase;
    walk_slot_(ATV::slot_of(P::initial_integrate), step_idx, true);
    walk_slot_(ATV::slot_of(P::post_integrate), step_idx, true);

    neighbor_pass_(step_idx, /*forward_if_kept=*/true);
    cpu::Comm* comm = context_.md.comm;

    walk_slot_(ATV::slot_of(P::pre_force), step_idx, true);
    walk_slot_(ATV::slot_of(P::force), step_idx, true);

    if (comm) {
        LaunchContext comm_ctx{context_, *frame_, ATV::slot_of(P::post_force),
                               step_idx,
                               /*forces_requested=*/true};
        timed(device_.profile(), comm_handle_rev_,
              [&] { comm->reverse_comm(comm_ctx); });
    }
    walk_slot_(ATV::slot_of(P::post_force), step_idx, true);
    walk_slot_(ATV::slot_of(P::final_integrate), step_idx, true);
    walk_slot_(ATV::slot_of(P::end_of_step), step_idx, true);
    // Stamp after end_of_step: a barostat or Deform rescaling the cell there
    // is the loop's own update (LAMMPS fix press/berendsen integrates the next
    // step on the forces it has), while a cell edit between `run()` calls
    // still differs from this stamp and re-initializes forces in prepare_run.
    force_box_revision_ = frame_->box.revision();
}

void Runtime::neighbor_pass_(BigInt step_idx, bool forward_if_kept) {
    using P = ATV::md::Phase;
    decide_neighbor_();
    const int pre_n = ATV::slot_of(P::pre_neighbor);
    const int neigh = ATV::slot_of(P::neighbor);
    if (!context_.md.reneighbor) {
        if (forward_if_kept)
            comm_refresh_(pre_n, step_idx);
        return;
    }
    walk_slot_(ATV::slot_of(P::pre_exchange), step_idx, true);
    comm_rebuild_(ATV::slot_of(P::pre_exchange), pre_n, step_idx);
    walk_slot_(pre_n, step_idx, true);
    if (verlet_.neighbor_comp)
        launch_engine_(verlet_.neighbor_comp, verlet_.neighbor_slot,
                       verlet_.neighbor_op, neigh, step_idx);
    walk_slot_(neigh, step_idx, true);
}

void Runtime::prepare_run(BigInt step_idx) {
    DispatchScope dispatch(this);
    // The capture buffer is (re)allocated only when its consumer set or the
    // population changed at a run boundary; otherwise this is a flag test.
    if (frame_)
        capture_->ensure(*frame_);
    if (plan_ && plan_->kind == PhaseKind::MD
        && !context_.exec.forces_requested)
        throw std::runtime_error(
            "MD requires forces; it cannot run inside an energy-only request");
    if (plan_ && plan_->kind == PhaseKind::MD && forces_ready_
        && force_box_revision_ != frame_->box.revision()) {
        // An external cell edit must invalidate forces before the first
        // half kick, not merely rebuild neighbors later in that step.
        forces_ready_ = false;
        contracts_ready_ = false;
    }
    if (!contracts_ready_)
        refresh_plan_(step_idx);
    if (plan_ && plan_->kind == PhaseKind::MD && context_.md.respa
        && !respa_columns_ready_()) {
        respa_add_columns_();
        forces_ready_ = false;
    }
    if (plan_ && plan_->kind == PhaseKind::Minimizer && !forces_ready_) {
        const bool saved = context_.exec.initializing_forces;
        context_.exec.initializing_forces = true;
        try {
            // Reuse the force-slot dispatcher, including halo and reverse comm.
            run_slot_(slot_of(ATV::minimizer::Phase::force), step_idx);
        } catch (...) {
            context_.exec.initializing_forces = saved;
            throw;
        }
        context_.exec.initializing_forces = saved;
        forces_ready_ = true;
    }
    if (!plan_ || plan_->kind != PhaseKind::MD || forces_ready_)
        return;
    // Setup is outside the measured step loop: keep the level and the
    // accumulated samples, including when initialization throws.
    Profile::Suspension suspend_profile(device_.profile());
    // LAMMPS src/verlet.cpp::setup, a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b.
    // Copyright (2003) Sandia Corporation. GPL-2.0-only.
    const bool saved = context_.exec.initializing_forces;
    struct Restore {
        bool& flag;
        bool saved;
        bool& ready;
        bool& contracts;
        ~Restore() {
            flag = saved;
            // A failed force assembly may leave ghost accumulators dirty.
            // Retry through the existing halo/list setup, never reuse them.
            if (!ready)
                contracts = false;
        }
    } restore{context_.exec.initializing_forces, saved, forces_ready_,
              contracts_ready_};
    context_.exec.initializing_forces = true;
    // One setup phase: `launch` the force phase, `initialize_forces` the
    // rest; under rRESPA only the ops of `level` (LAMMPS Respa::setup).
    auto setup_phase = [&](int phase, int level) {
        const auto& slot = plan_->slots[phase];
        const int saved_slot = active_slot_;
        struct RestoreSlot {
            int& slot;
            int saved;
            bool& pipeline;
            bool saved_pipeline;
            ~RestoreSlot() {
                slot = saved;
                pipeline = saved_pipeline;
            }
        } restore_slot{active_slot_, saved_slot, physical_pipeline_active_,
                       physical_pipeline_active_};
        active_slot_ = phase;
        physical_pipeline_active_ = true;
        for (std::size_t o = 0; o < slot.ops.size(); ++o) {
            const auto& op = slot.ops[o];
            if (op.component->verlet_engine())
                continue;
            if (level >= 0) {
                const int op_level =
                    respa_op_level_[static_cast<std::size_t>(phase)][o];
                if (op_level >= 0 && op_level != level)
                    continue;
            }
            LaunchContext ctx{
                context_,
                *frame_,
                phase,
                step_idx,
                slot.forces_requested && context_.exec.forces_requested,
                slot.stress_requested && context_.exec.stress_requested};
            const auto window = frame_->resolution_window();
            struct RestoreWindow {
                Frame& frame;
                ResolutionWindow saved;
                ~RestoreWindow() { frame.restore_resolution_window(saved); }
            } restore_window{*frame_, window};
            frame_->begin_resolution_window(kResolveBudgetPerLaunch);
            if (phase == slot_of(ATV::md::Phase::force))
                op.component->launch(ctx);
            else
                op.component->initialize_forces(ctx);
            end_window_(op.component);
        }
        flush_chunk_forces_();
    };
    using P = ATV::md::Phase;
    if (const auto* respa = context_.md.respa) {
        // LAMMPS Respa::setup: every level's forces from a clean start,
        // stored per level, then summed for the setup consumers.
        struct RestoreLevel {
            Context& context;
            ~RestoreLevel() {
                context.md.respa_level = context.md.respa_loop = -1;
            }
        } restore_level{context_};
        for (int level = 0; level < respa->levels(); ++level) {
            context_.md.respa_level = level;
            context_.md.respa_loop = respa->loop(level) - 1;
            setup_phase(slot_of(P::pre_force), level);
            setup_phase(slot_of(P::force), level);
            comm_after_force_(slot_of(P::post_force), step_idx);
            setup_phase(slot_of(P::post_force), level);
            respa_store_(level);
        }
        respa_sum_();
        context_.md.respa_level = context_.md.respa_loop = -1;
        setup_phase(slot_of(P::end_of_step), -1);
    } else {
        for (int phase = slot_of(P::pre_force);
             phase <= slot_of(P::end_of_step); ++phase) {
            if (phase == slot_of(P::final_integrate))
                continue;
            if (phase == slot_of(P::post_force))
                comm_after_force_(phase, step_idx);
            setup_phase(phase, -1);
        }
    }
    force_box_revision_ = frame_->box.revision();
    forces_ready_ = true;
}

namespace {

/// The end-of-iteration slot output hooks run in, or -1 for a plan kind
/// that has no per-run output (only MD and minimization do).
int output_slot(const Plan<cpu::Component>* plan) {
    if (!plan)
        return -1;
    if (plan->kind == PhaseKind::MD)
        return slot_of(ATV::md::Phase::end_of_step);
    if (plan->kind == PhaseKind::Minimizer)
        return slot_of(ATV::minimizer::Phase::end_of_step);
    return -1;
}

} // namespace

void Runtime::output_pass_(BigInt step_idx, bool final) {
    DispatchScope dispatch(this);
    const int phase = output_slot(plan_);
    if (phase < 0)
        return;
    for (auto* component : plan_->components()) {
        LaunchContext ctx{context_, *frame_, phase, step_idx};
        const auto window = frame_->resolution_window();
        struct RestoreWindow {
            Frame& frame;
            ResolutionWindow saved;
            ~RestoreWindow() { frame.restore_resolution_window(saved); }
        } restore_window{*frame_, window};
        frame_->begin_resolution_window(kResolveBudgetPerLaunch);
        if (final)
            component->final_output(ctx);
        else
            component->setup_output(ctx);
        end_window_(component);
    }
    flush_chunk_forces_();
}

bool single_pass_output(const LaunchContext& ctx) {
    const Runtime* runtime = ctx.runtime.exec.runtime;
    return runtime && runtime->active_kind() == PhaseKind::Evaluate;
}

void Runtime::setup_output(BigInt step_idx) {
    // LAMMPS src/output.cpp Output::setup, e8c4c278a8. Copyright (2003)
    // Sandia Corporation. GPL-2.0-only. Called by Run::command at the start
    // of every run — after Verlet::setup on a fresh one, alone (`run N pre
    // no`) on a continued one — and by Min::setup, to write dumps and thermo
    // for the current `update->ntimestep`. Each component applies its own
    // cadence and the `last_dump` never-twice rule.
    output_pass_(step_idx, /*final=*/false);
}

void Runtime::final_output(BigInt step_idx) {
    // LAMMPS src/min.cpp Min::run, e8c4c278a8. Copyright (2003) Sandia
    // Corporation. GPL-2.0-only. A minimization that stops before MAXITER
    // sets next_dump / next_thermo to the current timestep and calls
    // output->write: the final state is written once (never twice).
    output_pass_(step_idx, /*final=*/true);
}

void Runtime::step(BigInt step_idx) {
    DispatchScope dispatch(this);
    // A failed asynchronous consumer stops the run at the next step (an
    // atomic flag test), never leaving the loop to wait on space that will
    // not free.
    capture_->check();
    EvaluationTransaction::Scope history(evaluation_history_);
    prepare_run(step_idx);
    Profile& profile = device_.profile();
    profile.set_step(step_idx);
    const bool timing = profile.level() >= ProfileLevel::components;
    const auto step_t0 = timing ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
    if (plan_ && plan_->kind == PhaseKind::MD && context_.md.respa)
        step_respa_(step_idx);
    else if (plan_ && plan_->kind == PhaseKind::MD)
        step_verlet_(step_idx);
    else
        step_linear_(step_idx);
    if (timing) {
        const auto step_t1 = std::chrono::steady_clock::now();
        profile.set_loop(
            std::chrono::duration<double>(step_t1 - step_t0).count(), 1,
            static_cast<LocalInt>(frame_->nlocal()),
            static_cast<LocalInt>(frame_->nghost()));
    }
    history.accept();
}

void Runtime::step_stage(int slot, BigInt step_idx) {
    DispatchScope dispatch(this);
    if (!plan_ || slot < 0
        || static_cast<std::size_t>(slot) >= plan_->slots.size())
        throw std::out_of_range("Runtime::step_stage: invalid phase");
    if (plan_->kind == PhaseKind::MD)
        throw std::logic_error("MD stages require the coordinated Verlet step");
    prepare_run(step_idx);
    Profile& profile = device_.profile();
    profile.set_step(step_idx);
    const bool timing = profile.level() >= ProfileLevel::components;
    const auto start = timing ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    const bool physical = linear_force_slot(plan_->kind) >= 0;
    const bool force = is_linear_force_slot_(slot);
    if (force)
        decide_neighbor_();
    if (force)
        comm_before_force_(slot, step_idx);
    walk_slot_(slot, step_idx, physical);
    if (force)
        comm_after_force_(slot, step_idx);
    const bool last = static_cast<std::size_t>(slot + 1) == plan_->slots.size();
    if (timing)
        profile.set_loop(std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count(),
                         last ? 1 : 0, static_cast<LocalInt>(frame_->nlocal()),
                         static_cast<LocalInt>(frame_->nghost()));
}

// ── Nested plans ─────────────────────────────────────────────────────────────
//
// A sub-driver runs its own Plan on ITS PARENT'S runtime — this one. No second
// runtime, no second Context, no rebuilt domain decomposition, no re-bound
// frame. The nested plan's ops record their own profile sites,
// `<child node>/<phase>/<component>` (`scf/fock/...`), inside the parent op
// that dispatched them (the `nested_driver` site is inclusive): a physical
// child re-registers through `refresh_plan_`, any other child borrows the
// cached `NestedSites` of its plan for the scope of the dispatch. A
// line-search replay (`run_slot_`, below) stays untimed.
//
// ## Resolution windows on the replay paths
//
// `Runtime::step` is the reference semantics: it opens a window around each
// COMPONENT launch and closes it — `end_resolution_window` deactivates — before
// the next op, so a driver op is dispatched with NO constrained window active.
// A nested node's own driver-level lookups (MeanFieldMethod's force-span
// epilogue, for one; its SCF loop parks its own window already) are therefore
// charged to nobody.
//
// Both replay paths below can be entered from INSIDE a live window: `run_slot_`
// is called from an Optimizer's `launch` via `ctx.opt.reeval_forces`, and
// `step_plan` from a driver nested under such a call. So every op here —
// component and driver alike — saves the caller's window first and restores it
// afterwards. `restore_resolution_window` writes count, budget and active back
// together, so the caller resumes with its own count untouched and never pays
// for the nested work (before this, a nested RHF billed each line-search trial
// to the enclosing optimizer and blew its component budget after a few trials).
//
// A driver op is handed the default-constructed window — inactive, the exact
// state a step-level dispatch sees. It deliberately gets no
// `end_resolution_window`: that pairing exists only to run the NAMED overrun
// check, and a driver op has no component-sized budget to check against.
// `restore` alone is the complete counterpart to a saved snapshot (there is no
// window stack to unwind — `ResolutionState` is three atomics).

void Runtime::build_plan(const Plan<cpu::Component>& plan) {
#ifdef ATV_HAS_POTENTIALS
    std::vector<const ATV::internal::Charmm14*> weighted;
    // Each scheduled binding contributes, even when it borrows the same object.
    for (const auto& slot : plan.slots)
        for (const auto& op : slot.ops)
            if (auto* term = dynamic_cast<DihedralCharmm*>(op.component);
                term && !term->set_.endpoint_.weight.empty())
                weighted.push_back(&term->set_.endpoint_);
    if (!weighted.empty()) {
        for (auto* component : plan.components()) {
            if (auto* lj = dynamic_cast<PairLJCut*>(component)) {
                if (lj->s14_ != 0)
                    throw std::invalid_argument(
                        "DihedralCharmm: set ordinary LJ 1-4 scale to zero");
            } else if (auto* coul = dynamic_cast<PairCoulCut*>(component)) {
                const double k = coul->coulomb_;
                if (coul->s14_ != 0
                    || (k > 0 && k != context_.units.coulomb_constant()))
                    throw std::invalid_argument(
                        "DihedralCharmm: exclude ordinary Coulomb 1-4 and use "
                        "the run Coulomb constant");
            } else if (dynamic_cast<Pair*>(component)
                       || component->respa_term() == ATV::md::RespaTerm::pair)
                throw std::invalid_argument(
                    "DihedralCharmm: cannot establish 1-4 exclusions for "
                    + component->name());
        }
        DihedralCharmm::check_endpoints(*frame_, weighted);
    }
#endif
    BuildContext ctx{context_, *frame_};
    std::vector<cpu::Component*> acquired;
    try {
        for (auto* c : plan.components()) {
            if (multi_rank_dd(context_) && c->requires_full_frame())
                throw std::runtime_error(
                    c->name()
                    + ": requires a complete Frame and cannot be mounted on a "
                      "spatial partition");
            auto [it, inserted] = component_users_.emplace(
                c, ComponentUse{0, c->lifetime_.token(), c->nested_node()});
            if (!inserted && it->second.users == 0)
                throw std::logic_error("cyclic component lifecycle: "
                                       + c->name());
            if (inserted) {
                auto* node = it->second.node;
                bool first_node = false;
                try {
                    if (node) {
                        auto [node_it, node_inserted] =
                            node_users_.emplace(node, 0);
                        first_node = node_inserted;
                        if (!first_node && node_it->second == 0)
                            throw std::logic_error(
                                "cyclic nested driver lifecycle");
                    }
                    if (!node || first_node) {
                        if (c->requires_tag_index()
                            && frame_->meta.get(kTagIndex).empty())
                            frame_->rebuild_tag_index(0, frame_->nlocal());
                        c->build(ctx);
                    }
                    if (node)
                        ++node_users_.at(node);
                } catch (...) {
                    if (first_node)
                        node_users_.erase(node);
                    component_users_.erase(c);
                    throw;
                }
                component_order_.push_back(c);
            }
            ++component_users_.at(c).users;
            acquired.push_back(c);
        }
    } catch (...) {
        for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
            try {
                release_component_(*it);
            } catch (...) {
                ATV_WARN("component destroy failed during build rollback");
            }
        }
        throw;
    }
}

Runtime::ScopedPlan::ScopedPlan(Runtime& rt, const Plan<cpu::Component>& plan,
                                BigInt step_idx)
    : runtime_(rt), saved_plan_(rt.plan_), saved_md_(rt.context_.md),
      saved_contracts_(rt.contracts_ready_),
      saved_setup_(rt.verlet_setup_done_), saved_forces_(rt.forces_ready_),
      changed_(rt.plan_ != &plan),
      physical_(plan.kind == PhaseKind::MD
                || linear_force_slot(plan.kind) >= 0) {
    if (!changed_)
        return;
    // Forces the parent's slot accumulated so far belong to the parent's
    // frame state; land them before the child pass starts its own.
    rt.flush_chunk_forces_();
    if (physical_ && rt.physical_pipeline_active_)
        throw std::runtime_error(
            "a nested physical driver cannot replace geometry/accumulators "
            "during its parent's force/integration pipeline; mount it in an "
            "outer workflow or at MD end_of_step");
    if (physical_)
        saved_verlet_ = std::move(rt.verlet_);
    saved_handles_ = std::move(rt.op_handle_);
    saved_force_bindings_ = std::move(rt.force_bindings_);
    rt.plan_ = &plan;
    rt.contracts_ready_ = true;
    rt.verlet_setup_done_ = false;
    rt.forces_ready_ = false;
    if (!physical_) {
        nested_ = &rt.nested_sites_for_(plan);
        rt.op_handle_ = std::move(nested_->handles);
    }
    if (physical_) {
        try {
            rt.refresh_plan_(step_idx);
        } catch (...) {
            rt.plan_ = saved_plan_;
            rt.verlet_ = std::move(saved_verlet_);
            rt.op_handle_ = std::move(saved_handles_);
            rt.force_bindings_ = std::move(saved_force_bindings_);
            rt.context_.md = saved_md_;
            rt.context_.md.ghost = &rt.verlet_.ghost;
            rt.contracts_ready_ = false;
            rt.forces_ready_ = false;
            throw;
        }
    }
    // Electronic iterations borrow the existing communication services without
    // copying ghost contracts or rebuilding spatial state.
}

Runtime::ScopedPlan::~ScopedPlan() {
    if (!changed_)
        return;
    auto& rt = runtime_;
    rt.plan_ = saved_plan_;
    if (physical_)
        rt.verlet_ = std::move(saved_verlet_);
    if (nested_)
        nested_->handles = std::move(rt.op_handle_);
    rt.op_handle_ = std::move(saved_handles_);
    rt.force_bindings_ = std::move(saved_force_bindings_);
    rt.context_.md = saved_md_;
    rt.context_.md.ghost = &rt.verlet_.ghost;
    // A physical child may migrate/sort atoms and overwrite force accumulators.
    // Rebuild the parent halo/list and reseed before its next integration.
    rt.contracts_ready_ = saved_contracts_ && !physical_;
    rt.verlet_setup_done_ = saved_setup_ && !physical_;
    rt.forces_ready_ = saved_forces_ && !physical_;
}

Runtime::NestedSites&
Runtime::nested_sites_for_(const Plan<cpu::Component>& plan) {
    NestedSites* sites = nullptr;
    for (auto& known : nested_sites_)
        if (known->plan == &plan)
            sites = known.get();
    if (sites == nullptr) {
        nested_sites_.push_back(std::make_unique<NestedSites>());
        sites = nested_sites_.back().get();
        sites->plan = &plan;
    }
    // Steady state: one pointer compare per op, no allocation.
    Profile& profile = device_.profile();
    sites->components.resize(plan.slots.size());
    sites->handles.resize(plan.slots.size());
    for (std::size_t s = 0; s < plan.slots.size(); ++s) {
        const auto& ops = plan.slots[s].ops;
        auto& components = sites->components[s];
        auto& handles = sites->handles[s];
        components.resize(ops.size(), nullptr);
        handles.resize(ops.size(), kNoSite);
        for (std::size_t o = 0; o < ops.size(); ++o) {
            if (components[o] == ops[o].component)
                continue;
            handles[o] = profile.register_site(
                ProfileKey{plan.node_name(),
                           plan.phase_name(plan.slots[s].phase),
                           ops[o].component->profile_category(),
                           ops[o].component->name(), ""},
                ops[o].component);
            components[o] = ops[o].component;
        }
    }
    return *sites;
}

void Runtime::step_plan(const Plan<cpu::Component>& plan, BigInt step_idx) {
    DispatchScope dispatch(this);
    ScopedPlan active(*this, plan, step_idx);
    std::optional<EvaluationTransaction::Scope> history;
    if (plan.kind == PhaseKind::MD || plan.kind == PhaseKind::Evaluate
        || plan.kind == PhaseKind::Minimizer)
        history.emplace(evaluation_history_);
    prepare_run(step_idx);
    if (plan.kind == PhaseKind::MD)
        step_verlet_(step_idx);
    else
        step_linear_(step_idx);
    if (history)
        history->accept();
}

void Runtime::destroy_plan(const Plan<cpu::Component>& plan) {
    std::erase_if(nested_sites_,
                  [&](const auto& sites) { return sites->plan == &plan; });
    const auto objects = plan.components();
    std::exception_ptr failure;
    for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
        try {
            release_component_(*it);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}

void Runtime::release_component_(cpu::Component* component) {
    auto it = component_users_.find(component);
    if (it == component_users_.end())
        return;
    if (--it->second.users != 0)
        return;
    const ComponentUse use = it->second;
    component_users_.erase(it);
    component_order_.erase(std::remove(component_order_.begin(),
                                       component_order_.end(), component),
                           component_order_.end());
    // A borrowed object that died before this driver owns no resources any
    // more: its own destructor released them. Calling into it would be a
    // use-after-free, so only the bookkeeping is dropped.
    const bool alive = use.alive && *use.alive;
    if (auto* node = use.node) {
        const auto node_it = node_users_.find(node);
        if (node_it == node_users_.end())
            return;
        if (--node_it->second != 0)
            return;
        node_users_.erase(node_it);
    }
    if (alive)
        component->destroy(DestroyContext{context_, *frame_});
}

void Runtime::run_slot_(int slot_index, BigInt step_idx) {
    DispatchScope dispatch(this);
    const int saved_slot = active_slot_;
    struct RestoreSlot {
        int& slot;
        int saved;
        bool& pipeline;
        bool saved_pipeline;
        ~RestoreSlot() {
            slot = saved;
            pipeline = saved_pipeline;
        }
    } restore_slot{active_slot_, saved_slot, physical_pipeline_active_,
                   physical_pipeline_active_};
    active_slot_ = slot_index;
    physical_pipeline_active_ |=
        plan_->kind == PhaseKind::Evaluate
        || plan_->kind == PhaseKind::Minimizer || plan_->kind == PhaseKind::Vib
        || (plan_->kind == PhaseKind::MD
            && active_slot_ != slot_of(ATV::md::Phase::end_of_step));
    // The engine's own work below (skin test, halo refresh/rebuild, neighbor
    // build) resolves Frame columns too. It is not the calling optimizer's
    // lookups, so it runs outside that component's resolution window; the
    // caller's window, count included, comes back on exit. Each replayed op
    // still gets its own window.
    const auto caller_window = frame_->resolution_window();
    struct RestoreCallerWindow {
        Frame& frame;
        ResolutionWindow saved;
        ~RestoreCallerWindow() { frame.restore_resolution_window(saved); }
    } restore_caller_window{*frame_, caller_window};
    frame_->restore_resolution_window(ResolutionWindow{});
    // Replay every binding of one phase on the current frame — used for
    // line-search trial evaluations. Re-entrant: must not touch the profile
    // sites (op_handle_ indices belong to the outer step) and must not
    // recurse. Frequency gating is bypassed: a trial is not a simulation step.
    // Nested driver ops dispatch exactly the way step_plan does, resolution
    // window and force-request veto included: this replay runs INSIDE the
    // calling component's window (an Optimizer's, via ctx.opt.reeval_forces),
    // so the node is handed the step-level state and the caller's window is put
    // back afterwards — see the section note above step_plan. A line-search
    // trial inherits the enclosing phase's force policy, which for Minimize's
    // `force` phase is "yes": the search direction IS the gradient.
    // The replayed ops are deliberately untimed (a trial is not a step, and
    // op_handle_ indices belong to the bound plan's step); a nested driver
    // they re-enter records its own sites through step_plan.
    // Evaluate/Minimize force replay wraps `ctx.md.comm` the same way
    // `step_linear_` does (nflag XOR + reverse), otherwise a line-search
    // trial would see stale ghosts after the Plan lost CommBrick/Recv.
    const bool wrap = is_linear_force_slot_(slot_index);
    if (wrap) {
        decide_neighbor_();
        comm_before_force_(slot_index, step_idx);
    }
    for (auto& slot : plan_->slots) {
        if (slot.phase != slot_index)
            continue;
        for (auto& op : slot.ops) {
            if (wrap && op.component && op.component->verlet_engine())
                continue;
            LaunchContext ctx{context_,
                              *frame_,
                              slot.phase,
                              step_idx,
                              /*forces_requested=*/slot.forces_requested
                                  && context_.exec.forces_requested,
                              slot.stress_requested
                                  && context_.exec.stress_requested};
            const auto saved = frame_->resolution_window();
            struct RestoreWindow {
                Frame& frame;
                ResolutionWindow saved;
                ~RestoreWindow() { frame.restore_resolution_window(saved); }
            } restore{*frame_, saved};
            frame_->begin_resolution_window(kResolveBudgetPerLaunch);
            op.component->launch(ctx);
            end_window_(op.component);
        }
    }
    flush_chunk_forces_();
    if (wrap)
        comm_after_force_(slot_index, step_idx);
}

void Runtime::run(int n_steps) {
    ATV_INFO("running {} steps ({} atoms)", n_steps, frame_->nlocal());
    for (int s = 0; s < n_steps; ++s)
        step(s);
    ATV_INFO("run complete");
}

ComponentMemory Runtime::collect_component_memory() const {
    ComponentMemory out;
    if (plan_)
        for (const auto* c : plan_->components())
            out.by_category[static_cast<std::size_t>(c->profile_category())] +=
                c->memory_bytes();
    // Per-atom SoA + topology + tag map (the dominant "Atoms" bucket).
    if (frame_)
        out.atoms = frame_->block("atoms").memory_bytes();
    // Domain-decomposition tag→local map + ghost-tag list (Comm bucket).
    out.domain = domain_.memory_bytes();
    return out;
}

void Runtime::destroy_components() {
    if (!components_built_)
        return;
    // Drain and join the capture workers first so every captured frame is
    // consumed by live consumers before any component enters destroy(). A
    // consumer failure stays pending (raised by the driver's drain).
    capture_->stop();

    components_built_ = false;
    destroy_plan(*plan_);
}

void Runtime::unwind_failed_run() noexcept {
    failed_ = true;
    // Join readers before destroy callbacks release their captured state.
    capture_->stop();
    components_built_ = false;
    while (!component_order_.empty()) {
        auto* component = component_order_.back();
        // A node's destroy_on releases its children through this same registry.
        // Force the final release regardless of how many bindings shared it.
        component_users_[component].users = 1;
        try {
            release_component_(component);
        } catch (...) {
            ATV_WARN("component destroy failed while unwinding a run");
        }
    }
    component_users_.clear();
    node_users_.clear();
    contracts_ready_ = false;
    forces_ready_ = false;
    verlet_setup_done_ = false;
    try {
        shutdown();
    } catch (...) {
    }
}

void Runtime::shutdown() {
    ATV_DEBUG("CPU runtime shutting down");
    if (capture_) // null in a moved-from Runtime
        capture_->stop();
    context_.capture.buffer = nullptr;
    if (chunk_forces_)
        chunk_forces_->clear();
    context_.md.chunk_forces = nullptr;
    context_.exec.runtime =
        nullptr; // the Runtime is gone; no node may reach it
    domain_.release_comm(context_);
    frame_ = nullptr;
    plan_ = nullptr;
}

// ── rRESPA ──────────────────────────────────────────────────────────────
//
// Structural port of LAMMPS src/respa.cpp (Respa::setup, Respa::run,
// Respa::recurse, copy_flevel_f, copy_f_flevel, sum_flevel_f),
// e8c4c278a8599165a0321ebfcb4e4046ef79ad79. Copyright (2003) Sandia
// Corporation. GPL-2.0-only. LAMMPS keeps each style's energy and virial in
// the style; Atomiverse force components accumulate into the Frame, so a
// level stores its energy terms and virial next to its forces.

void Runtime::compile_respa_() {
    respa_op_level_.clear();
    const auto* respa = context_.md.respa;
    if (!respa || !plan_ || plan_->kind != PhaseKind::MD)
        return;
    respa_op_level_ = ATV::md::respa_op_levels(*plan_, *respa);
    respa_levels_.assign(static_cast<std::size_t>(respa->levels()), {});
    respa_force_keys_.clear();
    for (int k = 0; k < respa->levels(); ++k)
        respa_force_keys_.push_back("respa_f" + std::to_string(k));
}

bool Runtime::respa_columns_ready_() const {
    if (!frame_)
        return false;
    for (const auto& key : respa_force_keys_)
        if (!frame_->block("atoms").contains(key))
            return false;
    return true;
}

void Runtime::respa_add_columns_() {
    // LAMMPS fix RESPA: per-atom level forces that travel with the atom.
    auto& atoms = frame_->block("atoms");
    for (const auto& key : respa_force_keys_)
        if (!atoms.contains(key))
            atoms.insert(key, ColumnSpec{ColDType::Acc, 3, ColGroup::Core, 0,
                                         kColMigrate, kDynamicFieldId});
}

namespace {
ColKey<AccReal> respa_key(const std::string& key) {
    return ColKey<AccReal>{"atoms", key.c_str(), kDynamicFieldId,
                           ColDType::Acc};
}
} // namespace

void Runtime::respa_store_(int level) {
    // Respa::copy_f_flevel, plus the level's energy terms and virial.
    auto& f = *frame_;
    const int n = f.nlocal();
    AccReal* out =
        f.block("atoms").span(respa_key(respa_force_keys_[level])).data();
    const AccReal* fx = f.span(kAtom_fx).data();
    const AccReal* fy = f.span(kAtom_fy).data();
    const AccReal* fz = f.span(kAtom_fz).data();
    // On the team, split as the integrator splits the owned rows: each
    // thread copies the force rows it last reduced and kicks with next.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        out[3 * i] = fx[i];
        out[3 * i + 1] = fy[i];
        out[3 * i + 2] = fz[i];
    }
    auto& stored = respa_levels_[static_cast<std::size_t>(level)];
    stored.energy.clear();
    for (const auto* key : kEnergyAccumulators)
        stored.energy.push_back(f.meta.get(*key));
    for (int k = 0; k < 6; ++k)
        stored.stress[k] = f.meta.get(kStress)[k];
}

void Runtime::respa_load_(int level) {
    // Respa::copy_flevel_f: the integrator kicks with this level's forces.
    auto& f = *frame_;
    const int n = f.nlocal();
    const AccReal* in =
        f.block("atoms").span(respa_key(respa_force_keys_[level])).data();
    AccReal* fx = f.span(kAtom_fx).data();
    AccReal* fy = f.span(kAtom_fy).data();
    AccReal* fz = f.span(kAtom_fz).data();
#pragma omp parallel for schedule(static) // as respa_store_
    for (int i = 0; i < n; ++i) {
        fx[i] = in[3 * i];
        fy[i] = in[3 * i + 1];
        fz[i] = in[3 * i + 2];
    }
}

void Runtime::respa_sum_() {
    // Respa::sum_flevel_f, plus energy terms and virial: end_of_step,
    // thermo and the barostat see the step's total as under Verlet.
    respa_load_(0);
    auto& f = *frame_;
    const int n = f.nlocal();
    AccReal* fx = f.span(kAtom_fx).data();
    AccReal* fy = f.span(kAtom_fy).data();
    AccReal* fz = f.span(kAtom_fz).data();
    for (std::size_t level = 1; level < respa_force_keys_.size(); ++level) {
        const AccReal* in =
            f.block("atoms").span(respa_key(respa_force_keys_[level])).data();
#pragma omp parallel for schedule(static) // as respa_store_
        for (int i = 0; i < n; ++i) {
            fx[i] += in[3 * i];
            fy[i] += in[3 * i + 1];
            fz[i] += in[3 * i + 2];
        }
    }
    std::size_t e = 0;
    for (const auto* key : kEnergyAccumulators) {
        double total = 0;
        for (const auto& stored : respa_levels_)
            total += stored.energy.at(e);
        f.meta.get(*key) = total;
        ++e;
    }
    for (int k = 0; k < 6; ++k) {
        double total = 0;
        for (const auto& stored : respa_levels_)
            total += stored.stress[k];
        f.meta.get(kStress)[k] = total;
    }
}

void Runtime::step_respa_(BigInt step_idx) {
    struct RestoreLevel {
        Context& context;
        ~RestoreLevel() { context.md.respa_level = context.md.respa_loop = -1; }
    } restore_level{context_};
    using P = ATV::md::Phase;
    using K = ATV::md::RespaEvent::Kind;
    for (const auto& e : context_.md.respa->step_events()) {
        context_.md.respa_level = e.level;
        context_.md.respa_loop = e.iloop;
        switch (e.kind) {
        case K::load:
            respa_load_(e.level);
            break;
        case K::integrate:
            walk_slot_(slot_of(P::initial_integrate), step_idx, true);
            walk_slot_(slot_of(P::post_integrate), step_idx, true);
            break;
        case K::neighbor:
            neighbor_pass_(step_idx, /*forward_if_kept=*/false);
            break;
        case K::refresh:
            comm_refresh_(slot_of(P::pre_neighbor), static_cast<int>(step_idx));
            break;
        case K::force:
            walk_slot_(slot_of(P::pre_force), step_idx, true, e.level);
            walk_slot_(slot_of(P::force), step_idx, true, e.level);
            comm_after_force_(slot_of(P::post_force), step_idx);
            walk_slot_(slot_of(P::post_force), step_idx, true, e.level);
            break;
        case K::final:
            walk_slot_(slot_of(P::final_integrate), step_idx, true);
            break;
        case K::store:
            respa_store_(e.level);
            break;
        }
    }
    // Respa::run: needed in case end_of_step() or output() use total force.
    respa_sum_();
    context_.md.respa_level = context_.md.respa_loop = -1;
    walk_slot_(slot_of(ATV::md::Phase::end_of_step), step_idx, true);
    force_box_revision_ = frame_->box.revision();
}

} // namespace cpu
} // namespace ATV
