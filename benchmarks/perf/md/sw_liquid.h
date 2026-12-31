#pragma once
#include <cmath>
#include <random>

#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"

namespace atv_perf
{
inline void time_sw_liquid(Session& s, ATV::cpu::StillingerWeber sw)
{
    using namespace ATV;

    const int side = s.size(37);
    if (side < 4 || side > 1290)
        throw UsageError("choose a lattice side in [4,1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1 / .055);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    std::mt19937 random(1985);
    std::uniform_real_distribution<double> jitter(.28, .72);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 28.0855;
        f.span(kAtom_x)[i] = spacing * (i % side + jitter(random));
        f.span(kAtom_y)[i] = spacing * (i / side % side + jitter(random));
        f.span(kAtom_z)[i] = spacing * (layer + jitter(random));
    }
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{sw.neighbor_cutoff(), .3});
    eval.set_evaluator_ref(sw);
    eval.build();
    Timer timer(s, eval, f, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "atoms");
    s.metric("potential", f.meta.get(kEnergy), "eV");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += f.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace atv_perf
