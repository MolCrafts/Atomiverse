#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "nddo_water.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.ipea-forces.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "IPEA energy and analytic forces on distorted water clusters",
                  {"fresh"},
                  0.03,
                  1e-5}) {
    auto frame = nddo_water::water_cluster(s.size(64));
    const auto calls = s.steps(1);
    ATV::cuda::semiempirical::IPEA method;
    method.with_forces = true;
    auto run = [&] {
        ATV::cuda::Evaluate eval;
        eval.set_units("electronic");
        eval.set_evaluator_ref(method);
        eval.build();
        eval.run(frame);
    };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    s.check_invariant("scc", method.last_scc_residual(), method.scc_tol, "e",
                      "shell population residual");
}
} // namespace
