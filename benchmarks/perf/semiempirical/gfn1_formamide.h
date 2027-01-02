#pragma once
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include <type_traits>
namespace atv_perf
{
template <class Driver, class Method>
void gfn1_formamide(Session& s)
{
    using namespace ATV;
    const int copies = s.size(1);
    cpu::Frame f(6 * copies);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0},         {1.21, .04, -.03}, {-.68, 1.17, .10},
                                 {-.55, -.93, .04}, {-.21, 2.02, .36}, {-1.67, 1.13, -.11}};
    f.box = cpu::Box::cubic(12. * copies + 20.);
    for (int i = 0; i < 6 * copies; ++i)
    {
        f.span(kAtom_atomic_number)[i] = z[i % 6];
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        const int copy = i / 6;
        f.span(kAtom_x)[i] = xyz[i % 6][0] + 12. * copy;
        f.span(kAtom_y)[i] = xyz[i % 6][1];
        f.span(kAtom_z)[i] = xyz[i % 6][2];
    }
    Method model{0, 1, 10000};
    model.set_convergence(1e-11);
    model.set_max_iter(500);
    Driver eval;
    eval.set_units("metal");
    if constexpr (std::is_same_v<Driver, cpu::Evaluate>)
        eval.set_neighbor(cpu::NeighborList<>{12. * copies, 0.3});
    eval.on(evaluate::Phase::evaluate).add_ref(model);
    eval.build();
    auto run = [&] { eval.run(f); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
    if (copies == 1)
    {
        s.check_oracle("free_energy", f.meta.get(kEnergy), -11.633278534325209 * units::kHartreeInEv, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 formamide, thermal-pins.jsonl, 10000 K");
    }
}
} // namespace atv_perf
