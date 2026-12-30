#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/reaxff_bonds.h"
#include "methanol.h"
#include <fstream>
#include <sstream>

namespace
{
using namespace ATV;
using namespace atv_perf;

// 8000 periodic methanols (48000 atoms, 0.79 g/cm^3), 5 A cutoff, 0.5 A skin.
// atv_perf run --case component.bond.reaxff-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating samples on AMD EPYC 9655, one thread each. Component 0.0199655 s,
// LAMMPS 22 Jul 2025 Update 4 Pair 0.36073 s (run 1 pre no, no integration). Public
// Evaluate.run 0.0379398 s vs run 0 post no 0.422648 s. The isolated CHO reference
// still traverses zero-energy stages with charge equilibration disabled.
ATV_PERF_CASE(s, {"component.bond.reaxff-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Corrected reactive bonds in liquid-density methanol",
                  {"periodic"}})
{
    const int side = s.size(20);
    cpu::Frame f = methanol(side);
    const int n = f.nlocal();
    std::ifstream input(source_path("tests/data/reaxff_cho.txt"));
    std::ostringstream text;
    text << input.rdbuf();
    cpu::ReaxFFBonds term{text.str(), {{6, "C"}, {1, "H"}, {8, "O"}}};
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .5});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, f, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "atoms");
    s.metric("potential", f.meta.get(kEnergy), "kcal/mol");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += f.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "kcal/mol/angstrom", "Zero net force per atom");
    }
}
} // namespace
