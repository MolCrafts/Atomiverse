/// @brief Warm CPU GFN1 energy and forces for a line of distorted formamides.
#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide clusters",
                  {"formamide"},
                  0.03,
                  1e-5}) {
    const int copies = s.size(1);
    cpu::Frame f(6 * copies);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0},         {1.21, .04, -.03},
                                 {-.68, 1.17, .10}, {-.55, -.93, .04},
                                 {-.21, 2.02, .36}, {-1.67, 1.13, -.11}};
    f.box = cpu::Box::cubic(12. * copies + 20.);
    for (int i = 0; i < 6 * copies; ++i) {
        f.span(kAtom_atomic_number)[i] = z[i % 6];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = xyz[i % 6][0] + 12. * (i / 6);
        f.span(kAtom_y)[i] = xyz[i % 6][1];
        f.span(kAtom_z)[i] = xyz[i % 6][2];
    }
    cpu::semiempirical::GFN1 model;
    model.with_forces = true;
    model.scc_tol = 1e-11;
    model.max_scc = 500;
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.on(evaluate::Phase::evaluate).add_ref(model);
    eval.build();
    auto run = [&] { eval.run(f); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.check_invariant("shell_residual", model.last_scc_residual(),
                      model.scc_tol, "e", "Maximum shell SCC residual");
    if (copies == 1)
        s.check_oracle("free_energy", f.meta.get(kEnergy),
                       -11.625650618768734 * units::kHartreeInEv, 1e-4, 0.,
                       "eV",
                       "xtb 6.8.0 GFN1 formamide, thermal-pins.jsonl, 0 K");
}
} // namespace
