#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/dispersion_d3.h"
#include "methanol.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// PBE BJ, 8000 periodic methanols (48000 atoms, 0.79 g/cm^3), 12/6 A cutoffs, 0.5 A skin.
// atv_perf run --case component.pair.dispersion-d3-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating samples, AMD EPYC 9655, one thread each. Component 0.344699 s,
// LAMMPS 22 Jul 2025 Update 4 Pair 2.6088 s (run 1 pre no, no integration).
// Public Evaluate.run 0.436135 s vs run 0 post no 2.76464 s.
ATV_PERF_CASE(s, {"component.pair.dispersion-d3-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Two-body D3 dispersion in liquid-density methanol",
                  {"periodic"}})
{
    const int side = s.size(20);
    cpu::Frame f = methanol(side);
    const int n = f.nlocal();
    cpu::DispersionD3 term;
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .5});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, f, 1);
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
} // namespace
