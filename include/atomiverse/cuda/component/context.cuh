/// @file cuda/component/context.cuh
/// @brief cuda::Context -- CUDA execution context: flat core state (streams
/// + host-side box + the active loop's status/metrics) plus the classical
/// force-pipeline slice (arch-refactor-05-context).
///
/// Holds stream handles as void* to keep this header CUDA-free.
/// Components cast to cudaStream_t in their .cu implementations.
///
/// Homomorphic with `cpu::Context`: same-named slices carry the same
/// semantics. CUDA has no Sampling / Path driver, so only the `loop`, `md`
/// and `capture` slices exist on this backend — homomorphism means "same
/// slice, same meaning", not "same field set".
///
/// @see cuda::Frame for the device-side data
#pragma once

#include "atomiverse/core/precision.h"
#include <functional>
#include <type_traits>

#include "atomiverse/core/evaluation_history.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/respa.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cuda/frame/box.cuh"

namespace ATV {
namespace cuda {

struct PairList;
class Backend;
class CaptureBuffer;
class EventRing;

/// @brief Classical force-pipeline services (publishers: `NeighborList`,
///        `PairLJCut::build`, the multi-GPU comm layer). Mirrors
///        `cpu::DynamicsServices`; the exclusion CSR and the force-row
///        split live here because they belong to the same
///        publish-consume chain as `pair_list`.
///
/// CUDA MD nonbonded path is the **OpenMM cluster/tile engine** only
/// (see docs/developer/project-contract.md + `cuda-openmm-md` specs). There is no style enum.
struct DynamicsServices {
    /// Global thermal DOF, published by the backend before component build.
    BigInt n_dof_global = 0;
    /// @brief Constraints per owning-atom type, published with
    ///        `n_dof_global` (mirrors `cpu::DynamicsServices`). Valid only
    ///        when `constraints_by_type_known` (the host frame carries a
    ///        `type` column, or nothing is constrained).
    ///        Non-owning (the Backend owns the storage), indexed by type
    ///        id, `n_constraint_types` entries.
    const BigInt* n_constraints_by_type = nullptr;
    int n_constraint_types = 0;
    bool constraints_by_type_known = false;
    /// @brief Non-owning handle to the active neighbor pair list.
    ///
    /// Published by `NeighborList::build()` (and re-published on each
    /// `launch()`) and consumed by downstream force components (LJ) and
    /// observers. Kept here -- rather than on `cuda::Frame` -- so the
    /// frame stays confined to fundamental physical quantities. Null on
    /// drivers / configurations that carry no neighbor list. Mirrors
    /// `cpu::DynamicsServices::pair_list`.
    /// @see cuda::PairList
    const PairList* pair_list = nullptr;

    /// @brief Sorted exclusion CSR in original/local atom indices.
    /// Pair evaluators publish their fully excluded ordinary interactions
    /// here. NeighborList removes these pairs from geometric tile masks at
    /// rebuild only when s_excl is zero; nonzero LJ scaling stays in the force
    /// kernel. Fused Ewald evaluators restore scaled special interactions in
    /// their sparse exception pass.
    const int* excl_offsets = nullptr;
    const int* excl_partners = nullptr;
    double s_excl = 1.0;
    bool exclusions_baked = false; ///< Current tile masks contain exclusions.

    /// @brief Pair-force row restriction (multi-GPU owned/ghost split).
    ///
    /// A pair style computes one force row per atom. On a multi-GPU
    /// subdomain the frame's atom range is [owned | ghost]; ghost rows
    /// must NOT be computed: each owned atom's force is already complete
    /// from its own full neighbor list, so a ghost row's pair force is (a)
    /// wasted work and (b) WRONG when `reverse_comm` later ships ghost
    /// rows home — the pair part would double onto the owner (only bonded
    /// ghost deposits may travel). It also double-counts cross-boundary
    /// pair energy (each half-pair contribution appears on both GPUs).
    ///
    /// `n_force_rows < 0` (default): compute every atom row (single-GPU /
    /// driver path — unchanged). `n_force_rows >= 0` with `force_rows ==
    /// nullptr`: compute the owned prefix [0, n_force_rows). With
    /// `force_rows != nullptr`: compute the explicit row subset
    /// `force_rows[0..n_force_rows)` — the multi-GPU interior/boundary
    /// split that overlaps interior force with the halo exchange. Neighbor
    /// POSITIONS are always read from the full owned+ghost set regardless.
    int n_force_rows = -1;
    const int* force_rows = nullptr;

    /// @brief rRESPA schedule of the run (LAMMPS `run_style respa`), or
    ///        null under velocity Verlet. Published by the MD driver before
    ///        component build; host memory, read on the host only.
    const ATV::md::Respa* respa = nullptr;
    /// @brief 0-based level of the launch in flight, -1 outside a level
    ///        (setup, neighbor and end-of-step phases, Verlet).
    int respa_level = -1;
    /// @brief Pass of `respa_level` within one pass of the next level out.
    int respa_loop = -1;
};

/// @brief The active loop node's status + metrics (publisher: the running Driver).
///
/// Non-owning: a Driver owns its own `IterationStatus` and `ConvergenceMetrics` and points
/// these here for the duration of its loop. So a nested driver's components write to
/// the NESTED loop's status, never the parent's. Mirrors `cpu::LoopServices`.
struct LoopServices {
    /// @brief Stop channel. A component may set `stop_requested`; it must NOT set
    /// `converged` — declaring success is a Criterion's job, not a component's.
    IterationStatus* status = nullptr;

    /// @brief Where components publish what they measured, for handlers to judge.
    /// `cuda::minimizer::ConvCheck` writes it after its one pinned D2H per iteration.
    ConvergenceMetrics* metrics = nullptr;
};

/// @brief Requests inherited by a nested loop on the same Backend.
/// These flags describe evaluation intent, not physical Frame state. A nested
/// slot narrows output requests and restores this slice even when it throws.
struct ExecServices {
    /// Public run convention inherited by children while a fixed-convention
    /// solver temporarily prepares Context::units for its numeric arrays.
    /// Borrowed only for the synchronous unit-boundary scope.
    const units::UnitSystem* inherited_units = nullptr;
    bool forces_requested = true;
    bool stress_requested = true;
    bool initializing_forces = false;
    bool trial_evaluation = false;
    Backend* backend =
        nullptr; ///< Borrowed execution owner; never a second runtime.
    EvaluationTransaction* evaluation_transaction = nullptr;
    bool energy_requested = true;
};

struct OptimizationServices {
    /// Reentrant force-phase service owned by the active minimizer: enqueues
    /// one force-phase evaluation on the stream (no sync, no fault check —
    /// the caller judges the trial on the device).
    std::function<void(bool)> reeval_forces;
};

/// @brief CUDA execution context passed to components via
///        build/launch/destroy contexts.
///
/// Components must launch kernels onto these streams, never the default
/// stream.
struct Context {
    void* stream = nullptr; ///< Main CUDA stream (cast to cudaStream_t in .cu).

    /// @brief The run's LAMMPS `units` style (publisher: the Driver, before
    ///        any component builds; default lj). Host-side: a component reads
    ///        the factors it needs here and passes them to its kernels as
    ///        launch arguments. @see cpu::Context::units
    units::UnitSystem units = units::UnitSystem::lj();
    void* defer_stream =
        nullptr; ///< Secondary stream for deferrable operations.

    /// @brief The backend's profiling handle (owned by the Backend): what
    ///        `ATV_PROFILE_SCOPE(ctx, "...")` brackets on (`ctx.stream` of the
    ///        launch in flight, `cuda/device/event_ring.cuh`), and the device
    ///        counter block (`EventRing::counter`). Records nothing below
    ///        `ProfileLevel::scopes`; null outside a backend.
    EventRing* profile = nullptr;

    /// @brief The **active loop node's** status and metrics.
    ///
    /// Both are OWNED BY THE LOOP (`cuda::Driver` holds them as members), not by
    /// the Context — the Context only points at whichever loop is currently running.
    /// It used to be an `IterationStatus` here BY VALUE, and that is the shape of a bug
    /// that shipped twice on the CPU side: a component (there `LBFGS`, here
    /// `ConvCheck`) wrote `converged = true` onto the one shared status, so an inner
    /// loop's convergence could stop the loop ABOVE it. A pointer that points at the
    /// current loop cannot reach the loop above it.
    ///
    /// A component **measures** into `metrics` and may **request a stop** via `status`.
    /// It does not declare convergence: that is a `cuda::Criterion`'s job.
    /// @see cuda/driver/criterion.cuh
    LoopServices loop;

    ExecServices exec; ///< Parent evaluation intent for nested dispatch.
    OptimizationServices opt;

    /// @brief Cell kernel argument with a backend-owned device cache view.
    /// Host values select invariant geometry specializations and initialize
    /// build resources. Kernels resolve Box::current() at entry; physical cell
    /// changes are published by the backend after changes_box() bindings.
    cuda::Box host_box;

    /// @brief Device copy of the current step index, maintained by the
    ///        backend each step. Kernels that need the step read it here so
    ///        a replayed step graph sees the step it runs; null outside a
    ///        backend (kernels then fall back to the host step).
    const long long* device_step = nullptr;

    DynamicsServices md; ///< Classical force-pipeline slice.

    /// @brief The driver's shared asynchronous capture buffer (owned by the
    ///        Backend; `cuda::CaptureBuffer`). Every asynchronous consumer
    ///        (`cuda::AsyncConsumer`) subscribes to it at build.
    CaptureBuffer* capture = nullptr;
};

// Slices are plain aggregates and the Context stays non-polymorphic — components
// receive it by reference in every lifecycle hook, and a vtable here would mean the
// Context could be subclassed into carrying behaviour. Mirrors the CPU asserts.
static_assert(std::is_trivially_copyable_v<DynamicsServices>);
static_assert(std::is_trivially_copyable_v<LoopServices>);
static_assert(std::is_trivially_copyable_v<ExecServices>);
static_assert(!std::is_polymorphic_v<Context>);

} // namespace cuda
} // namespace ATV
