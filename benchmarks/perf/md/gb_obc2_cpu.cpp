#include "../harness/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/gb_obc2.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.gb-obc2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "OBC-II with ACE on a periodic charged lattice",
                  {"periodic"}}) {
    const int side = s.size(16);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(3 * side);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_charge)[i] = i % 2 ? 0.4 : -0.4;
        f.span(kAtom_x)[i] = 1 + 3 * (i % side) + 0.03 * (i % 5);
        f.span(kAtom_y)[i] = 1 + 3 * (i / side % side);
        f.span(kAtom_z)[i] = 1 + 3 * (i / side / side);
    }
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::md::NeighborList<>{10, 0.5});
    eval.set_evaluator(cpu::GbObc2{
        {1.5, 1.7}, {0.8, 0.9}, cpu::GbObc2::Mode::CutoffPeriodic, 10});
    s.instrument(eval);
    eval.build();
    auto evaluate = [&] { eval.run(f); };
    s.warmup(evaluate);
    s.measure(1, "evaluation", evaluate);
    s.attach(eval);
    s.metric("potential", f.meta.get(kEnergy), "kcal/mol");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += f.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "kcal/mol/angstrom",
                          "Newton pair forces sum to zero per atom");
    }
}
} // namespace
