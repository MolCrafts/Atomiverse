/// @file benchmarks/perf/semiempirical/dftb0_cpu.cpp
/// @brief Non-SCC mio water clusters, fresh or retained method per call.
#include <numeric>

#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "nddo_water.h"

namespace {
using namespace atv_perf;
using ATV::cpu::semiempirical::DFTB0;

ATV_PERF_CASE(s, {"semiempirical.dftb0.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB0 water clusters, --size in molecules",
                  {"energy-cold", "energy-warm", "forces-cold", "forces-warm"},
                  0.03,
                  1e-5}) {
    auto frame = nddo_water::water_cluster(s.size(16));
    const bool cold = s.variant().ends_with("-cold");
    const bool forces = s.variant().starts_with("forces");
    DFTB0 method;
    auto call = [&] {
        if (cold)
            method = DFTB0{};
        if (forces)
            method.forces(frame);
        else
            method.run(frame);
    };
    s.warmup(call);
    const auto calls = s.steps(10);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge",
                      std::accumulate(q.data(), q.data() + frame.nlocal(), 0.0),
                      1e-7, "e", "Neutral closed-shell water cluster");
}
} // namespace
