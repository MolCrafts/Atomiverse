#include "atomiverse/cpu/montecarlo/mc.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/montecarlo/gcmc.h"
#include "atomiverse/cpu/montecarlo/npt_mc.h"
#include "atomiverse/cpu/montecarlo/transmutation_move.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace ATV::cpu::mc
{

using ATV::sampling::Phase;

MC::MC(std::uint64_t seed, EmptyPlan /*unused*/) : rng_(seed) {}

MC::MC(std::uint64_t seed) : MC(seed, EmptyPlan{})
{
    this->on(Phase::energy).add(cpu::ZeroForces{}, -1000).add(cpu::ZeroEnergy{}, -999);
}

MC::MC(AccReal temperature_K, std::uint64_t seed) : MC(seed) { set_nvt(temperature_K); }

MC::~MC() { this->flush_live_(); }

void MC::set_nvt(AccReal temperature_K) { this->set_outcome(cpu::Metropolis{temperature_K, rng_}); }

void MC::set_semigrand(AccReal temperature, AccReal delta_mu)
{
    this->set_outcome(cpu::Metropolis{temperature, rng_, delta_mu});
}

bool MC::semigrand_(const cpu::OutcomePolicy* outcome)
{
    const auto* policy = dynamic_cast<const cpu::Metropolis*>(outcome);
    return policy != nullptr && policy->delta_mu().has_value();
}

void MC::set_npt(AccReal temperature_K, AccReal pressure)
{
    this->set_outcome(NptMetropolis{temperature_K, pressure, rng_});
}

void MC::set_gcmc(AccReal temperature_K, AccReal mu, AccReal mass)
{
    this->set_outcome(GcmcMetropolis{temperature_K, mu, mass, rng_});
}

BigInt MC::run(cpu::Frame& frame, BigInt budget)
{
    if (budget < 0)
        throw std::invalid_argument("MC step budget must be nonnegative");
    if (this->plan().kind != PhaseKind::Sampling)
        throw std::logic_error("Build the MC driver before running it");
    if (this->begin_run_(frame))
    {
        bootstrapped_ = false;
        changed_connectivity_ = false;
        current_energy_ = 0;
        current_volume_ = 0;
    }
    const BigInt completed = advance_(*this->backend_, frame, budget);
    this->backend_->drain_capture();
    return completed;
}

void MC::publish_schedule_(cpu::Context& context)
{
    // Movers size their rollback storage before the first proposal.
    context.mc.proposal = &proposal_;
}

void MC::build_on(cpu::Runtime& runtime)
{
    auto& proposal = runtime.context().mc.proposal;
    const detail::ScopeExit restore([&proposal, parent = proposal] { proposal = parent; });
    publish_schedule_(runtime.context());
    Driver<Phase>::build_on(runtime);
    bootstrapped_ = false;
}

BigInt MC::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (!ctx.exec.runtime)
        throw std::runtime_error("MC nested execution requires a parent Runtime");
    if (budget < 0)
        throw std::invalid_argument("MC step budget must be nonnegative");
    auto& runtime = *ctx.exec.runtime;
    const detail::ScopeExit restore([&ctx, &frame, mc = ctx.mc, loop = ctx.loop, window = frame.resolution_window()] {
        ctx.mc = mc;
        ctx.loop = loop;
        frame.restore_resolution_window(window);
    });
    frame.restore_resolution_window(ResolutionWindow{});
    ctx.loop.status = &this->mutable_outer_status();
    ctx.loop.metrics = &this->metrics();
    cpu::Runtime::ScopedPlan active(runtime, this->plan(), 0);
    return advance_(runtime, frame, budget);
}

void MC::install_defaults()
{
    const auto scan = this->scan_pending_infra_();
    this->throw_if_missing_neighbor_list_(scan, "MC",
                                          "Add `mc.set_neighbor(cpu::NeighborList<>{cutoff, skin, 1, 0, "
                                          "true})`.");
    // A geometry patch is indexed by row. Scoring must preserve row order
    // until the trial has been committed or rolled back.
    this->for_each_pending_mut([](cpu::Component& component) {
        if (cpu::NeighborProvider* provider = component.neighbor_provider())
            provider->forbid_row_reordering();
    });
}

void MC::validate_components() const
{
    this->require_mover();
    const bool semigrand = semigrand_(this->outcome_.get());
    int generators = 0;
    for (const auto& binding : this->mounted())
    {
        const auto& component = *binding.component;
        if (binding.phase == ATV::slot_of(Phase::energy) && component.frequency() > 1)
            throw std::runtime_error("MC energy components must run at every trial: " + component.name());
        if (semigrand && (component.provides_energy() || component.provides_force()))
        {
            const auto* lj = dynamic_cast<const cpu::PairLJCut*>(&component);
            if (!lj || lj->tail_correction())
                throw std::invalid_argument("Semigrand MC requires LJCut without tail correction");
        }
        if (binding.phase == ATV::slot_of(Phase::propose) && dynamic_cast<const cpu::Mover*>(&component) != nullptr)
        {
            ++generators;
            if (semigrand != (dynamic_cast<const TransmutationMove*>(&component) != nullptr))
                throw std::invalid_argument("MC requires set_semigrand and a direct TransmutationMove together");
        }
    }
    if (generators != 1)
        throw std::runtime_error("MC requires exactly one proposer; use MoveSelector to mix movers");
    this->require_energy();
    if (!this->outcome_)
    {
        throw std::runtime_error("MC requires an equilibrium outcome policy (set_nvt, set_npt, "
                                 "set_gcmc, set_semigrand or set_outcome)");
    }
}

bool MC::phase_wants_forces(Phase phase) const { return phase != Phase::energy || semigrand_(this->outcome_.get()); }

BigInt MC::advance_(cpu::Runtime& runtime, cpu::Frame& frame, BigInt budget)
{
    auto& context = runtime.context();
    context.mc.proposal = &proposal_;
    context.mc.rng = &rng_;
    prepare_sampling_(runtime, frame);
    current_volume_ = frame.box.volume();

    BigInt completed = 0;
    while (completed < budget)
    {
        this->mutable_outer_status().reset();
        const BigInt step = this->step_counter_;
        if (!advance_step_(runtime, frame, step))
            break;
        this->next_step_();
        current_volume_ = frame.box.volume();
        runtime.step_stage(ATV::slot_of(Phase::end_of_step), step);
        ++completed;
        if (this->poll_criteria_(step, frame, context) != Verdict::Continue)
            break;
    }
    return completed;
}

void MC::prepare_sampling_(cpu::Runtime& runtime, cpu::Frame& frame)
{
    if (bootstrapped_)
        return;
    score_(runtime, -1);
    // Periodic ghosts can grow the atoms block during the first score. Refresh the mover's
    // full reservation on that layout. Semigrand flips need one row.
    const int rows = std::max(proposal_.patch().capacity(), semigrand_(this->outcome_.get()) ? 1 : 0);
    if (rows > 0)
        proposal_.reserve_rows(frame, rows);
    this->start_outcome_(frame, runtime.context());
    current_energy_ = frame.meta.get(kEnergy);
    bootstrapped_ = true;
}

bool MC::advance_step_(cpu::Runtime& runtime, cpu::Frame& frame, BigInt step)
{
    // A complete tag index is derived entirely from the rows in the
    // transaction. Avoid allocating one hash node per atom per trial.
    // Partial or stale maps must still be snapshotted verbatim.
    const auto complete_index = [&] {
        const auto& index = frame.meta.get(kTagIndex);
        const int n = frame.nlocal();
        if (index.empty() || index.size() != static_cast<std::size_t>(n))
            return false;
        const auto tags = std::as_const(frame).span(kAtom_tag);
        return std::ranges::all_of(index, [&](const auto& entry) {
            const auto [tag, row] = entry;
            return row >= 0 && row < n && tags[row] == tag;
        });
    };
    const bool derived_index = complete_index();
    auto metadata_before = [&] {
        if (!derived_index)
            return frame.meta;
        TagIndex& index = frame.meta.get(kTagIndex);
        TagIndex saved;
        index.swap(saved);
        const detail::ScopeExit restore([&] { index.swap(saved); });
        return frame.meta;
    }();
    const auto rollback = [&] {
        proposal_.rollback(frame);
        const bool reuse = derived_index && complete_index();
        if (reuse)
            metadata_before.get(kTagIndex).swap(frame.meta.get(kTagIndex));
        frame.meta = std::move(metadata_before);
        if (derived_index && !reuse)
            frame.rebuild_tag_index(0, frame.nlocal());
    };
    // A previous trial's ghost rebuild can invalidate the patch layout. Refresh the
    // largest mover reservation before launching the next proposal.
    if (const int rows = proposal_.patch().capacity(); rows > 0)
        proposal_.reserve_rows(frame, rows);
    proposal_.begin(Transaction::Verb::None, frame);
    auto outcome = Outcome::Rollback;
    try
    {
        {
            auto& context = runtime.context();
            auto& evaluate_trial = context.mc.evaluate_trial;
            const detail::ScopeExit restore([&evaluate_trial, saved = evaluate_trial] { evaluate_trial = saved; });
            const std::function<AccReal()> score_candidate = [&] {
                auto& flag = context.exec.trial_evaluation;
                const detail::ScopeExit restore_flag([&flag, saved = flag] { flag = saved; });
                flag = true;
                runtime.run_stage(Phase::energy, step);
                return frame.meta.get(kEnergy);
            };
            evaluate_trial = &score_candidate;
            runtime.step_stage(ATV::slot_of(Phase::propose), step);
        }
        score_(runtime, step);
        outcome = this->decide_outcome_(frame, step, runtime.context());
    }
    catch (...)
    {
        rollback();
        throw;
    }
    const auto verb = static_cast<std::size_t>(proposal_.verb());
    if (outcome == Outcome::Rollback)
    {
        rollback();
        // Evaluators can publish outputs outside the geometry patch.
        score_(runtime, step);
    }
    else
    {
        current_energy_ = frame.meta.get(kEnergy);
        changed_connectivity_ |= proposal_.connectivity_changed();
        ++accepts_[verb];
    }
    ++attempts_[verb];
    return true;
}

void MC::score_(cpu::Runtime& runtime, BigInt step)
{
    auto& exec = runtime.context().exec;
    const detail::ScopeExit restore([&exec, saved = exec.trial_evaluation] { exec.trial_evaluation = saved; });
    exec.trial_evaluation = true;
    runtime.step_stage(ATV::slot_of(Phase::energy), step);
}

long long MC::attempts() const
{
    require_trial_statistics_();
    return std::accumulate(attempts_.begin(), attempts_.end(), 0LL);
}

AccReal MC::current_energy() const { return current_energy_; }

long long MC::accepts() const
{
    require_trial_statistics_();
    return std::accumulate(accepts_.begin(), accepts_.end(), 0LL);
}

long long MC::attempts(Transaction::Verb verb) const
{
    require_trial_statistics_();
    return attempts_[static_cast<std::size_t>(verb)];
}

long long MC::accepts(Transaction::Verb verb) const
{
    require_trial_statistics_();
    return accepts_[static_cast<std::size_t>(verb)];
}

double MC::acceptance_ratio() const
{
    const auto total = attempts();
    return total > 0 ? static_cast<double>(accepts()) / total : 0.0;
}

double MC::acceptance_ratio(Transaction::Verb verb) const
{
    const auto total = attempts(verb);
    return total > 0 ? static_cast<double>(accepts(verb)) / total : 0.0;
}

} // namespace ATV::cpu::mc
