#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "nddo_water.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.ipea-forces.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA energy and analytic forces on distorted water clusters",
                  {"fresh"},
                  0.03,
                  1e-5}) {
    auto frame = nddo_water::water_cluster(s.size(64));
    const auto calls = s.steps(1);
    cpu::semiempirical::IPEA method;
    method.with_forces = true;
    auto run = [&] { cpu::single_point(frame, method); };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    s.check_invariant("scc", method.last_scc_residual(), method.scc_tol, "e",
                      "shell population residual");
}
} // namespace
