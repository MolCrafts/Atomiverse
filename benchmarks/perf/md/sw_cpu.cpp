#include <cmath>
#include <random>

#include "../harness/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.sw-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Stillinger-Weber silicon at liquid density",
                  {"periodic"}}) {
    const int side = s.size(37);
    if (side < 4 || side > 1290)
        throw UsageError("choose a lattice side in [4,1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1 / .055);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    std::mt19937 random(1985);
    std::uniform_real_distribution<double> jitter(.28, .72);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 28.0855;
        f.span(kAtom_x)[i] = spacing * (i % side + jitter(random));
        f.span(kAtom_y)[i] = spacing * (i / side % side + jitter(random));
        f.span(kAtom_z)[i] = spacing * (i / side / side + jitter(random));
    }
    cpu::SWPotential p{molrs::Element::Si, "stillinger-weber"};
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::md::NeighborList<>{p.cutoff(), .3});
    eval.set_evaluator(cpu::StillingerWeber{p});
    s.instrument(eval);
    eval.build();
    auto evaluate = [&] { eval.run(f); };
    s.warmup(evaluate);
    s.measure(1, "evaluation", evaluate);
    s.attach(eval);
    s.metric("atoms", n, "atoms");
    s.metric("potential", f.meta.get(kEnergy), "eV");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += f.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom",
                          "Zero net force per atom");
    }
}
} // namespace
