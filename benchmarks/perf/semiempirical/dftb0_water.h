#pragma once

#include "nddo_water.h"
#include <numeric>

namespace atv_perf
{
template <class DFTB0>
void dftb0_water(Session& s)
{
    auto frame = nddo_water::water_cluster(s.size(16));
    const bool cold = s.variant().ends_with("-cold");
    const bool forces = s.variant().starts_with("forces");
    DFTB0 method;
    auto evaluate = [&](DFTB0& active) {
        if (forces)
        {
            active.calc_forces(frame);
        }
        else
        {
            active.calc_energy(frame);
        }
    };
    auto call = [&] {
        if (cold)
        {
            DFTB0 fresh;
            evaluate(fresh);
        }
        else
        {
            evaluate(method);
        }
    };
    s.warmup(call);
    const auto calls = s.steps(10);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.0), 1e-7, "e",
                      "Neutral closed-shell water cluster");
}
} // namespace atv_perf
