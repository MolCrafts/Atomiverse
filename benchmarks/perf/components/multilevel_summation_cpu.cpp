#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/multilevel_summation.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// 46,656 ions in an open 108 Å cube, metal units, cutoff 10 Å, skin 1 Å, order 6 on 32³.
// atv_perf run --case component.kspace.multilevel-summation-cpu --size 36 --threads 1 --warmup 1 --repeats 1
// Best of five alternating runs on AMD EPYC 9655, one active thread each.
// Component 0.0374953 s vs LAMMPS 2025.7.22.4.0 Pair + Kspace 0.116734 s
// (run 1 pre no, fixed ions). Evaluate.run 0.0723676 s vs run 0 post no 0.170682 s.
ATV_PERF_CASE(s, {"component.kspace.multilevel-summation-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Multilevel Coulomb sum for displaced ions in an open cube",
                  {"open"}})
{
    const int side = s.size(36);
    if (side < 2 || side > 400 || side % 2 != 0)
        throw UsageError("choose an even lattice side from 2 through 400");
    const int n = side * side * side;
    const double length = 3. * side;
    cpu::Frame frame(n);
    frame.box = cpu::Box(Mat3::diagonal(length, length, length), {false, false, false});
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / side / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1.;
        frame.span(kAtom_charge)[i] = 1. - 2 * ((x + y + z) % 2);
        frame.span(kAtom_x)[i] = 3 * x + 1.5 + (i * 13 % 31 - 15) * .02;
        frame.span(kAtom_y)[i] = 3 * y + 1.5 + (i * 17 % 29 - 14) * .02;
        frame.span(kAtom_z)[i] = 3 * z + 1.5 + (i * 19 % 23 - 11) * .02;
    }
    cpu::MultilevelSummation term(10., {32, 32, 32}, 6);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{10., 1.});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("ions", n, "atoms");
    s.metric("potential", frame.meta.get(kEnergy), "eV");
    if (side == 36)
    {
        s.check_oracle("pe", frame.meta.get(kEnergy), -194856.3525776596, 0., 1.e-8, "eV",
                       "LAMMPS 2025.7.22.4.0, same ions, coul/msm 10 table 0, msm 1e-5 mesh 32^3 order 6, "
                       "cutoff/adjust no pressure/scalar no, dielectric 14.399645/14.399645478487878, run 0 pe");
    }
    s.check_invariant("energy", frame.meta.get(kEnergy) - frame.meta.get(kEnergyPair), 1e-12, "eV",
                      "All energy belongs to the Coulomb term");
}
} // namespace
