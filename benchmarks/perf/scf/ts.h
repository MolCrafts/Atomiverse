#pragma once
#include "water_chain.h"

namespace atv_perf::water_chain
{
template <class Reference, class Method, class Refresh>
void measure_ts(Session& s, Refresh refresh)
{
    using namespace ATV;
    const int waters = s.size(4);
    if (waters < 1)
        throw UsageError("positive water count required");
    auto frame = water_chain::make(waters);
    frame.box = cpu::Box{};
    Reference hf(cpu::scf::BasisSet::STO3G, 0, water_chain::kScfTol, water_chain::kMaxIterations);
    Method ts(hf, .94, 20);
    auto run = [&] {
        refresh(hf, frame);
        ts.calc_forces(frame);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!std::isfinite(ts.correction().total.energy))
        throw std::runtime_error("nonfinite TS energy");
    s.metric("atoms", 3 * waters, "count");
    s.metric("iterations", hf.iterations(), "count");
    s.metric("grid_points", ts.correction().grid_points, "count");
    s.metric("nao", 7 * waters, "count");
    s.metric("occupied_virtual", 10 * waters * waters, "count");
}
} // namespace atv_perf::water_chain
