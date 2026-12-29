/// @file benchmarks/perf/components/rebo_cpu.cpp
/// @brief Twisted C4H6 at liquid density, 0.75 g/cm³.
#include <cmath>

#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/rebo.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case component.pair.rebo-cpu --steps 10 --threads 1 --warmup 1 --repeats 1
// Five alternating samples, 5000 C4H6 molecules (50000 atoms). LAMMPS 22 Jul 2025 update 4,
// metal, CH.rebo, neighbor 0.3 bin, no integration, thermo 1, run 10 pre no, Pair timer.
// AMD EPYC 9655, one thread each. Best ten calls 0.352627 s here and 1.052100 s in LAMMPS.
// Same setup, five alternating batches of five Python calls. Best seconds per call
// for Evaluate.run(frame) and LAMMPS run 0 post no were 0.078167 and 0.315492.
ATV_PERF_CASE(s, {"component.pair.rebo-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Second-generation C/H bond order at liquid density",
                  {"periodic"}})
{
    constexpr double molecule[][3] = {{-.65, -.20, .20},    {.70, -.07, .15},  {-1.4, 1.02, .37}, {1.42, -1.29, .58},
                                      {-1.12, -1.10, -.08}, {1.21, .77, -.32}, {-2.42, .82, .55}, {-1.1, 1.74, -.39},
                                      {2.49, -1.16, .62},   {.92, -2.14, .15}};
    constexpr int n = 50000;
    cpu::Frame frame(n);
    frame.box = cpu::Box::orthorhombic(76, 90, 87.5);
    for (int i = 0; i < n; ++i)
    {
        const int cell = i / 10;
        const int layer = cell / 200;
        const auto& pos = molecule[i % 10];
        const double shift = .1 * std::sin(cell * 17.);
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i % 10 < 4 ? 0 : 1;
        frame.span(kAtom_atomic_number)[i] = i % 10 < 4 ? 6 : 1;
        frame.span(kAtom_mass)[i] = i % 10 < 4 ? 12.011 : 1.008;
        frame.span(kAtom_x)[i] = 7.6 * (cell % 10 + .5) + pos[0] + shift;
        frame.span(kAtom_y)[i] = 4.5 * (cell / 10 % 20 + .5) + pos[1];
        frame.span(kAtom_z)[i] = 3.5 * (layer + .5) + pos[2] - shift;
    }
    cpu::REBO term;
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{term.neighbor_cutoff(), .3});
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "atoms");
    s.check_oracle("energy", frame.meta.get(kEnergy), -206411.65771504556, 0, 1e-8, "eV",
                   "LAMMPS 22 Jul 2025 update 4, metal, rebo CH.rebo C H, 0.3 A skin, run 0 pe");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
