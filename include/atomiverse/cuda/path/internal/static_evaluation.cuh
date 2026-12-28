#pragma once
#include "atomiverse/cuda/component/criterion.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include <stdexcept>
#include <string>

namespace ATV::cuda::path::internal {

/// A path search replays the evaluators inside its own device loop, so they
/// have to run synchronously at every evaluation.
inline void require_static_schedule(const Plan<Component>& plan,
                                    const std::string& method) {
    for (const auto& slot : plan.slots)
        for (const auto& op : slot.ops)
            if (op.scheduling == Scheduling::deferrable
                || slot.phase == slot_of(ATV::evaluate::Phase::finalize)
                || op.frequency > 1)
                throw std::invalid_argument(
                    method
                    + ": only synchronous force phases at every evaluation "
                      "are supported");
}

/// Call after the first evaluation, which builds the neighbor list eagerly.
inline void require_capturable(const Plan<Component>& plan,
                               const std::string& method) {
    for (auto* component : plan.components())
        if (!dynamic_cast<Criterion*>(component)
            && !component->graph_capturable())
            throw std::invalid_argument(
                method + ": not graph capturable: " + component->name());
}

/// Evaluate the forces on @p lane, possibly while it records a graph.
inline void evaluate_static(Backend& backend, cudaStream_t lane) {
    struct Restore {
        Context& ctx;
        void* stream;
        ~Restore() { ctx.stream = stream; }
    } restore{backend.context(), backend.context().stream};
    backend.context().stream = lane;
    backend.execute_phases(0, 0, slot_of(ATV::evaluate::Phase::finalize));
}

} // namespace ATV::cuda::path::internal
