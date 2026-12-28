#include "atomiverse/cpu/montecarlo/kmc.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::mc {

KMC::KMC(std::uint64_t seed) : MC(seed, EmptyPlan{}) {}

KMC::~KMC() { this->flush_live_(); }

KMC& KMC::set_event(std::shared_ptr<Event> event) {
    this->require_mutable_();
    if (!event)
        throw std::invalid_argument(
            "KMC::set_event requires an event component");
    if (this->live_ || this->attached_runtime_)
        throw std::logic_error("Configure the KMC event before running");
    event_ = std::move(event);
    return *this;
}

KMC& KMC::set_selector(std::shared_ptr<EventSelector> selector) {
    this->require_mutable_();
    if (!selector)
        throw std::invalid_argument("KMC::set_selector requires a selector");
    if (this->live_ || this->attached_runtime_)
        throw std::logic_error("Configure the KMC selector before running");
    selector_ = std::move(selector);
    return *this;
}

AccReal KMC::current_energy() const {
    throw std::logic_error("KMC does not evaluate energy");
}

void KMC::require_trial_statistics_() const {
    throw std::logic_error(
        "KMC counts executed events and physical time. Trial statistics are "
        "only available for equilibrium MC.");
}

void KMC::validate_components() const {
    if (!event_)
        throw std::runtime_error("KMC requires an event component (set_event)");
    if (!selector_)
        throw std::runtime_error("KMC requires a selector (set_selector)");
    if (this->outcome_)
        throw std::runtime_error(
            "KMC cannot use an equilibrium outcome policy");
    for (const auto& binding : this->mounted()) {
        if (binding.phase != ATV::slot_of(ATV::sampling::Phase::end_of_step))
            throw std::runtime_error("KMC only runs end-of-step components: "
                                     + binding.component->name());
    }
}

void KMC::prepare_sampling_(cpu::Runtime& runtime, cpu::Frame& frame) {
    if (runtime.context().mpi_size != 1)
        throw std::runtime_error("KMC requires a single MPI rank");
    const double time = internal::initial_clock(frame);
    if (!frame.meta.contains(kKineticTime.key))
        frame.meta.insert(kKineticTime, time);
}

bool KMC::advance_step_(cpu::Runtime& runtime, cpu::Frame& frame, BigInt) {
    cpu::Runtime::DispatchScope dispatch(&runtime);
    event_rates_.clear();
    event_->rates(frame, event_rates_);
    const auto selected = selector_->draw(event_rates_, rng_);
    if (!selected)
        return false;

    const double previous_time = frame.meta.get(kKineticTime);
    const double event_time = previous_time + selected->waiting_time;
    if (!std::isfinite(event_time) || event_time <= previous_time)
        throw std::overflow_error("KMC time cannot represent the next event");

    const auto metadata_before = frame.meta;
    proposal_.begin(Transaction::Verb::None, frame);
    try {
        const auto result = event_->apply(frame, selected->index, proposal_);
        if (result.displacement
            && !std::ranges::all_of(*result.displacement,
                                    [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument(
                "KMC event displacement must be finite");
        frame.meta.upsert_serializable(kKineticEventId.key, result.id);
        frame.meta.upsert_serializable(kKineticWaitingTime.key,
                                       selected->waiting_time);
        frame.meta.upsert_serializable(kKineticHasDisplacement.key,
                                       result.displacement.has_value());
        frame.meta.upsert_serializable(
            kKineticDisplacement.key,
            result.displacement.value_or(MetaF64x3{}));
        frame.meta.set(kKineticTime, event_time);
    } catch (...) {
        proposal_.rollback(frame);
        frame.meta = metadata_before;
        throw;
    }
    return true;
}

} // namespace ATV::cpu::mc
