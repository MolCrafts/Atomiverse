#include "../core/perf.h"
#include "../minimize/cell_lj.h"
#include "atomiverse/cpu/observe/widom.h"
#include "atomiverse/cpu/units/frame.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s,
    {"observe.widom-mixture-cpu", Backend::cpu, Scope::warm_e2e, "Shifted LJ probe in a binary FCC fluid", {"binary"}})
{
    const int side = s.size(23);
    if (side < 1 || side > 812)
        throw UsageError("Use an FCC side between 1 and 812");
    auto host = minimize::lj_frame(side);
    units::annotate(host, "lj");
    auto types = host.span(kAtom_type);
    for (int i = 0; i < host.nlocal(); ++i)
        types[i] = 3 * (i % 2);
    constexpr int trials = 10000;
    cpu::Widom probe(1.25, 9, {{9, 0, .5, .75}, {9, 3, 1., .875}}, 2.5, trials, 1);
    probe.set_neighbor(cpu::NeighborList<>{2.5, .3});
    auto run = [&] { probe.sample(host); };
    s.warmup(run);
    s.measure({.units = trials,
               .unit = "trial",
               .run = run,
               .reset = [&] { probe.reset(); },
               .subtract = {},
               .recorded = {}});
    const auto& weights = probe.trial_weights();
    const double mean = std::accumulate(weights.begin(), weights.end(), 0.) / trials;
    s.metric("atoms", host.nlocal(), "count");
    s.metric("mu_ex", probe.mu_ex(), "lj");
    s.check_invariant("attempts", probe.n_insertions() - trials, 0, "count", "All sites count");
    s.check_invariant("finite chemical potential", std::isfinite(probe.mu_ex()) ? 0 : 1, 0, "count", "Finite trials");
    s.check_invariant("mean weight", mean - std::exp(-probe.mu_ex() / probe.temperature()), 1e-12, "1",
                      "Widom potential-distribution theorem");
}
} // namespace
