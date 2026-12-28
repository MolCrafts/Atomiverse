/// @file cpu/evaluate/evaluate.h
/// @brief cpu::Evaluate — concrete one-pass evaluator driver.
///
/// `cpu::Evaluate` is the user-facing CPU single-point preset — a
/// `Driver<evaluate::Phase>` that runs the registered evaluator components
/// exactly once on the current `cpu::Frame` and returns. One pass IS the
/// termination: no time advance, no minimization loop.
///
/// Single-point energy / force / property workflows go here. Exposes the same
/// categorical setter API as `cpu::md::MD` (minus the time-evolution and
/// optimizer setters): set_evaluator, set_evaluator, set_angle, set_dihedral,
/// set_neighbor, set_observer, set_record — all inherited from Driver.
///
/// Auto-adds ZeroForces and ZeroEnergy at `evaluate::Phase::prepare`
/// (orders -1000 / -999) so frame fields start clean before evaluators
/// write to them.
///
/// **MPI / domain decomposition.** Halo / exchange / reverse live on
/// `ctx.md.comm` (`Runtime::step_linear_` wraps the evaluate slot). The
/// Plan still mounts `md::mpi::Reduce` so Frame metadata is a system
/// total before finalize:
///
/// @code
///   prepare  @ -1000  ZeroForces        (ctor)
///   prepare  @  -999  ZeroEnergy        (ctor)
///   prepare  @  -998  ZeroStress        (ctor)
///   evaluate @   -10  NeighborList      (set_neighbor)
///   evaluate @     0  pair / bonded evaluators, concrete methods
///   evaluate @   +20  md::mpi::Reduce   (install_defaults; makes the Frame
///                                        metadata global *before* the
///                                        finalize phase and the caller read
///                                        them)
/// @endcode
///
/// Without the Runtime wrap a multi-rank single point is silently wrong
/// rather than loud: `Runtime::set_frame` still slabs the Frame, so every
/// rank owns a ghost-free slab, the neighbor list enumerates intra-slab
/// pairs only, and `frame.meta.get(kEnergy)` is a rank-local partial
/// masquerading as a system total.
///
/// `add()` and `on(phase).add()` from the underlying `Driver<>`
/// remain public for user-defined hooks (e.g. a concrete SCF method
/// registered via `add(cpu::scf::RHF{BasisSet::STO3G})`).
///
/// Inheritance: Evaluate → Driver<evaluate::Phase> →
/// Driver<evaluate::Phase, cpu::device_tag>. There is no `EvaluateDriver` category in
/// between any more — a class whose whole contribution was "loop exactly once" is a
/// *budget of one*, not a taxonomy.
///
/// @code{.cpp}
///   // SCF energy + forces (default) — bind a concrete method
///   cpu::scf::RKS rks{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE};
///   cpu::Evaluate eval;
///   eval.on(evaluate::Phase::evaluate).add(std::move(rks));
///   eval.build();
///   eval.run(frame);
///
///   // Force-field force evaluation cpu::Evaluate eval2;
///   eval2.set_evaluator(cpu::PairLJCut{eps, sigma, cutoff});
///   eval2.set_neighbor(cpu::md::NeighborList<>{cutoff, skin});
///   eval2.build();
///   eval2.run(frame);
/// @endcode
#pragma once

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/reduce.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#endif

namespace ATV::cpu
{

#ifdef ATV_HAS_MOLPY
namespace internal
{
// Only the native pass may release the Python GIL. Keep the import and
// writeback together so both entry points preserve molpy's row-based topology.
struct EvaluationIndex
{
    TagIndex index;
    std::vector<TagInt> tags;
};

template <class Pass>
void evaluate_molpy(molrs::FrameRef& frame, std::string_view units, Pass pass, bool qm_mask = false,
                    const AtomViews& views = {}, EvaluationIndex* previous_index = nullptr,
                    SpecialList special = SpecialList::build)
{
    EvaluationIndex saved;
    if (previous_index)
        saved = std::exchange(*previous_index, {});
    auto work = materialize(frame, EmptyHost::reject, std::move(saved.index), units, {}, FixedAtoms::reject, special,
                            qm_mask, views, saved.tags);
    const int n = work.nlocal();
    auto& tags = saved.tags;
    tags.resize(n);
    if (n)
        std::copy_n(std::as_const(work).span(kAtom_tag).data(), n, tags.begin());
    pass(work);
    if (work.nlocal() != n)
        throw std::runtime_error("Evaluate changed the owned atom count");
    if (n && !std::equal(tags.begin(), tags.end(), std::as_const(work).span(kAtom_tag).data()) &&
        !work.restore_import_order(tags.data(), n))
        throw std::runtime_error("Evaluate must preserve the unique imported atom tags");
    // Reusable geometry already passed the same-profile check at import.
    const bool same_units = views.storage && views.storage->reusable;
    write_back(work, frame, !same_units, views);
    if (previous_index)
    {
        // Only direct bonded plans leave the imported map untouched.
        // For arbitrary components revalidate the donated map entry by entry.
        if (special != SpecialList::omit)
            tags.clear();
        previous_index->tags = std::move(tags);
        previous_index->index.swap(work.meta.get(kTagIndex));
    }
    if (same_units)
        views.storage->frame.emplace(std::move(work));
}
} // namespace internal
#endif

/// @brief One-pass evaluator preset — "compute these quantities at this geometry".
///
/// Single-point energy, force, density, dipole, charge. Categorical setters (set_evaluator,
/// set_evaluator, set_angle, set_dihedral, set_neighbor, set_observer, set_record) come from
/// Driver.
///
/// **No criterion.** One pass is not a termination policy — there is no loop to terminate.
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime throws, as in the base
class Evaluate : public Driver<ATV::evaluate::Phase>
{
  public:
    Evaluate()
    {
        this->on(ATV::evaluate::Phase::prepare).add(cpu::ZeroForces{}, -1000);
        this->on(ATV::evaluate::Phase::prepare).add(cpu::ZeroEnergy{}, -999);
        // kStress accumulates from the pair/bonded virials just like the
        // forces do; a reused Evaluate driver would otherwise sum the virial
        // over every pass (mirrors MD's ZeroStress at pre_force −998).
        this->on(ATV::evaluate::Phase::prepare).add(cpu::ZeroStress{}, -998);
    }

    /// @brief Run a single evaluation pass through the compiled Plan.
    /// @param frame Host-resident system state, updated in place.
    void run(cpu::Frame& frame) { run(frame, /*step=*/0); }

    /// @brief One-pass evaluation at a caller-chosen step index.
    ///
    /// Same lifecycle as `run(frame)` (setup → one Plan pass → teardown). The
    /// step index is what time-dependent components see on `LaunchContext::step`
    /// (e.g. oscillating field phase). Prefer this over reaching into protected
    /// `setup_pass` / `step_once` — Frame remains the only user I/O token.
    ///
    /// @param frame Host-resident system state, updated in place.
    /// @param step 0-based step index published to components for this pass.
    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method): one pass replaces the step loop of the base.
    void run(cpu::Frame& frame, int step)
    {
        setup_pass(frame);
        EvaluationTransaction::Scope history(this->backend_->evaluation_transaction());
        step_once(step);
        teardown_pass();
        history.accept();
    }

    /// @brief User-facing entry — evaluate the system stored in a molpy.Frame.
    ///
    /// Materializes the molpy.Frame into a transient `cpu::Frame`, runs one evaluation
    /// pass on it, and writes the results back into the *same* molpy.Frame. The borrow
    /// window is strictly this one call. Results follow the original molpy row order.
    /// @param frame molpy.Frame handle (input geometry + output sink).
#ifdef ATV_HAS_MOLPY
    void run(molrs::FrameRef& frame)
    {
        internal::evaluate_molpy(frame, this->units().name(), [this](Frame& work) { run(work); });
    }
#endif

  protected:
    /// @brief Attach `md::mpi::Reduce` on the evaluate slot, then require a
    /// neighbor list. Halo / exchange / reverse live on `ctx.md.comm`.
    ///
    /// Reduce sits at +20 so the total the caller reads off the Frame is a
    /// system total, not this rank's partial. Deduped by name: `pending_`
    /// survives `build()`, so an unguarded add would mount a second copy
    /// on every re-build — and a second Reduce allreduces the already-global
    /// scalars, multiplying the reported energy by the rank count.
    /// Single-rank: structural no-op, so the serial number is unchanged
    /// to the ULP.
    void install_defaults() override
    {
        const auto s = this->scan_pending_infra_();

        if (!this->pending_named_("reduce"))
            this->on(ATV::evaluate::Phase::evaluate).add(md::mpi::Reduce{}, +20);

        this->throw_if_missing_neighbor_list_(s, "Evaluate",
                                              "Add `eval.set_neighbor(cpu::md::NeighborList<>{cutoff, skin})`.");
    }

    void validate_components() const override
    {
        ATV::evaluate::internal::require_output(this->scan_pending_infra_(), ATV::cpu::Evaluate::throw_missing);
    }
};

} // namespace ATV::cpu
