#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/reaxff_bonds.h"
#include <fstream>
#include <sstream>

namespace
{
using namespace ATV;
using namespace atv_perf;

// 8000 periodic methanols (48000 atoms, 0.79 g/cm^3), 5 A cutoff, 0.5 A skin.
// atv_perf run --case component.bond.reaxff-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating samples on AMD EPYC 9655, one thread each. Component 0.0147856 s,
// LAMMPS 22 Jul 2025 Update 4 Pair 0.34085 s (run 1 pre no, no integration). Public
// Evaluate.run 0.0295242 s vs run 0 post no 0.413069 s. The isolated CHO reference
// still traverses zero-energy stages with charge equilibration disabled.
ATV_PERF_CASE(s, {"component.bond.reaxff-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Corrected reactive bonds in liquid-density methanol",
                  {"periodic"}})
{
    const int side = s.size(20);
    if (side < 3 || side > 700)
        throw UsageError("choose a lattice side in [3,700]");
    const int n = 6 * side * side * side;
    constexpr double spacing = 4.07;
    constexpr double offset[][3] = {{-.77, .013, .031},  {.65, -.025, .01},    {.98, .90, .086},
                                    {-1.13, 1.03, .043}, {-1.13, -.515, .892}, {-1.13, -.51, -.892}};
    constexpr int species[] = {6, 8, 1, 1, 1, 1};
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int m = i / 6;
        const int layer = m / side / side;
        const int k = i % 6;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = species[k];
        f.span(kAtom_type)[i] = k == 0 ? 0 : k == 1 ? 2 : 1;
        f.span(kAtom_mass)[i] = k == 0 ? 12 : k == 1 ? 15.999 : 1.008;
        f.span(kAtom_x)[i] = spacing * (m % side + .5) + offset[k][0];
        f.span(kAtom_y)[i] = spacing * (m / side % side + .5) + offset[k][1];
        f.span(kAtom_z)[i] = spacing * (layer + .5) + offset[k][2];
    }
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
