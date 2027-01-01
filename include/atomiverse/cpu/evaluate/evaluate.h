/// @file cpu/evaluate/evaluate.h
/// @brief cpu::Evaluate — concrete one-pass evaluator driver.
///
/// `cpu::Evaluate` is the user-facing CPU single-point preset — a
/// `Driver<evaluate::Phase>` that runs the registered evaluator components
/// exactly once on the current `cpu::Frame` and returns. One pass IS the
/// termination: no time advance, no minimization loop.
///
/// The setters set_evaluator, set_neighbor, set_observer and set_record come from Driver.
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
/// Every rank owns only its slab of the Frame (`Runtime::set_frame`), so without the halo
/// exchange and the `Reduce` the pair energy would be a rank-local partial sum.
///
/// `on(phase).add()` binds any other component, for example a concrete SCF method.
///
/// @code{.cpp}
///   // SCF energy + forces (default) — bind a concrete method
///   cpu::scf::RKS rks{cpu::scf::BasisSet::STO3G, cpu::xc::XCType::PBE};
///   cpu::Evaluate eval;
///   eval.on(evaluate::Phase::evaluate).add(std::move(rks));
///   eval.build();
///   eval.run(frame);
///
/// // Force-field energy and forces
/// cpu::Evaluate eval2;
///   eval2.set_evaluator(cpu::PairLJCut{eps, sigma, cutoff});
///   eval2.set_neighbor(cpu::NeighborList<>{cutoff, skin});
///   eval2.build();
///   eval2.run(frame);
/// @endcode
#pragma once

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/communication/reduce.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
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

template <class Driver, class Pass>
void evaluate_molpy(Driver& driver, molrs::FrameRef& frame, Pass pass, bool qm_mask = false,
                    const AtomViews& views = {}, EvaluationIndex* previous_index = nullptr,
                    SpecialList special = SpecialList::build)
{
    EvaluationIndex saved;
    if (previous_index)
        saved = std::exchange(*previous_index, {});
    const std::string_view target = driver.units().name();
    // A full-frame evaluator can need an exact displacement across a cutoff.
    // Keep the source until row order is restored. Direct bonded plans still
    // borrow their same-unit input columns during materialization.
    const bool retain = !views.direct_bonded && driver.requires_full_frame();
    auto work =
        materialize(frame, EmptyHost::reject, std::move(saved.index), retain ? std::nullopt : std::optional{target}, {},
                    FixedAtoms::reject, special, qm_mask, views, saved.tags);
    std::optional<Frame> input;
    if (retain && units::frame_profile(work) != target)
    {
        const auto from = units::PhysicalUnits::from_style(units::frame_profile(work), units::reduced_reference(work));
        const auto to = units::PhysicalUnits::from_style(target);
        if (from.length().scale != to.length().scale)
        {
            input.emplace(std::move(work));
            work = units::convert(*input, target);
            if (input->meta.get(kTagIndex).empty())
                input->rebuild_tag_index(0, input->nlocal());
        }
        else
        {
            work = units::convert(std::move(work), target);
        }
    }
    const int n = work.nlocal();
    auto& tags = saved.tags;
    tags.resize(n);
    if (n)
        std::copy_n(std::as_const(work).span(kAtom_tag).data(), n, tags.begin());
    pass([&] { driver.run_(work, input ? &*input : nullptr); });
    if (work.nlocal() != n)
        throw std::runtime_error("Evaluate changed the owned atom count");
    if (n && !std::equal(tags.begin(), tags.end(), std::as_const(work).span(kAtom_tag).data()) &&
        !work.restore_import_order(tags.data(), n))
        throw std::runtime_error("Evaluate must preserve the unique imported atom tags");
    // Reusable geometry already passed the same-profile check at import.
    const bool same_units = views.storage && views.storage->reusable;
    if (input)
    {
        // A single point publishes results at the supplied geometry. Leave
        // the input columns alone, including flags absent from the input.
        const auto profile = units::frame_profile(*input);
        work =
            units::convert(std::move(work), profile, profile == "lj" ? units::reduced_reference(*input) : std::nullopt);
        for (const auto* key : {"x", "y", "z", "image"})
            work.block("atoms").mark_unset(key);
        work.box = input->box;
    }
    write_back(work, frame, !input && !same_units, views);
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
    void run(cpu::Frame& frame) { run_(frame, nullptr); }

  private:
#ifdef ATV_HAS_MOLPY
    template <class DriverType, class Pass>
    friend void internal::evaluate_molpy(DriverType& driver, molrs::FrameRef& frame, Pass pass, bool qm_mask,
                                         const internal::AtomViews& views, internal::EvaluationIndex* previous_index,
                                         internal::SpecialList special);
#endif
    void run_(Frame& frame, const Frame* input)
    {
        const internal::FrameEvaluation evaluation(*this);
        // The binding can configure spatial sorting anew on every pass.
        NeighborProvider* provider = nullptr;
        bool stable = false;
        for_each_pending_mut([&](Component& component) {
            if (auto* list = component.neighbor_provider())
                provider = list;
            stable = stable || component.requires_stable_rows();
        });
        if (provider && stable)
            provider->forbid_row_reordering();
        setup_pass(frame);
        auto& source = this->backend_->context().exec.input_geometry;
        const ATV::detail::ScopeExit clear([&source] { source = nullptr; });
        source = input;
        EvaluationTransaction::Scope history(this->backend_->evaluation_transaction());
        step_once(0);
        teardown_pass();
        history.accept();
    }

  public:
    /// @brief User-facing entry — evaluate the system stored in a molpy.Frame.
    ///
    /// Materializes the molpy.Frame into a transient `cpu::Frame`, runs one evaluation
    /// pass on it, and writes the results back into the *same* molpy.Frame. The borrow
    /// window is strictly this one call. Results follow the original molpy row order.
    /// @param frame molpy.Frame handle (input geometry + output sink).
#ifdef ATV_HAS_MOLPY
    void run(molrs::FrameRef& frame)
    {
        const internal::FrameEvaluation evaluation(*this);
        internal::evaluate_molpy(*this, frame, [](auto run) { run(); });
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
                                              "Add `eval.set_neighbor(cpu::NeighborList<>{cutoff, skin})`.");
    }

    void validate_components() const override
    {
        std::unordered_set<std::string_view> measurements;
        for_each_pending([&](const Component& component) {
            if (const auto* observer = dynamic_cast<const Observer*>(&component))
            {
                const auto key = observer->standalone_output();
                if (!key.empty() && !measurements.insert(key).second)
                    throw std::invalid_argument("Evaluate: duplicate observer output " + std::string(key));
            }
        });
        if (!measurements.empty())
            return;
        ATV::evaluate::internal::require_output(this->scan_pending_infra_(), ATV::cpu::Evaluate::throw_missing);
    }
};

} // namespace ATV::cpu
