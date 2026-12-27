#pragma once
#include "water_chain.h"

namespace atv_perf::water_chain {
template <class Method, class Reference>
void measure_impulse(Session& s, Reference& hf) {
    const int waters = s.size(16);
    if (waters < 1)
        throw UsageError("--size must be positive");
    const auto steps = s.steps(10);
    auto frame = make(waters);
    Method rt(hf, .01, steps, {0., 0., 1e-4}, s.variant() == "frozen", steps);
    auto run = [&] {
        if constexpr (requires { hf.reset_history(); })
            hf.reset_history();
        const auto trace = rt.run(frame);
        if (!(std::abs(trace.samples.back().electrons - 10 * waters) <= 1e-9))
            throw std::runtime_error("RTTDHF electron count drift");
    };
    s.warmup(run);
    s.measure(steps, "step", run);
    s.metric("nao", 7 * waters, "count");
    s.metric("steps_per_call", steps, "count");
    s.metric("dense_eri_bytes", 8 * std::pow(7. * waters, 4), "bytes");
}
} // namespace atv_perf::water_chain
