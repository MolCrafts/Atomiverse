#pragma once
#include "water_chain.h"
#include <limits>

namespace atv_perf::npa {
template <class Solve>
void measure(Session& s, Solve solve) {
    const int waters = s.size(4);
    if (waters > std::numeric_limits<int>::max() / 7)
        throw UsageError("STO-3G orbital count exceeds the index range");
    auto frame = water_chain::make(waters);
    const bool baseline = s.variant() == "scf";
    auto run = [&] { solve(frame, baseline); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("atoms", 3 * waters, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied_per_spin", 5 * waters, "count");
}
} // namespace atv_perf::npa
