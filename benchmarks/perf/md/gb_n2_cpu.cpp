#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/gb_n2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case md.gb-n2-cpu --size 37 --threads 1 --repeats 1
// 50,653 atoms, 10 Å cutoff, energy and forces, best of five alternating samples.
// AMD EPYC 9655, one thread each. Native 0.342826 s, OpenMM 8.6.1.dev-b399af4 CPU 1.34979 s.
// Both polar terms use 138.93545764498222 kJ nm/mol/e².
ATV_PERF_CASE(
    s, {"md.gb-n2-cpu", Backend::cpu, Scope::warm_e2e, "GB-Neck2 with ACE on a neutral periodic lattice", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(3 * side);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i % 2;
        frame.span(kAtom_mass)[i] = 12;
        frame.span(kAtom_charge)[i] = i % 2 ? 0.4 : -0.4;
        frame.span(kAtom_x)[i] = 1 + 3 * (i % side) + 0.03 * (i % 5);
        frame.span(kAtom_y)[i] = 1 + 3 * (i / side % side);
        const int layer = i / side / side;
        frame.span(kAtom_z)[i] = 1 + 3 * layer;
    }
    if (n % 2)
        frame.span(kAtom_charge)[n - 1] = 0;
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{10, 0.5});
    eval.set_evaluator(cpu::GbN2{{1.17, 1.775},
                                 {1.425952, 1.058554},
                                 {0.78844, 0.733756},
                                 {0.798699, 0.506378},
                                 {0.437334, 0.205844},
                                 cpu::GbN2::Mode::CutoffPeriodic,
                                 10});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("potential", frame.meta.get(kEnergy), "kcal/mol");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "kcal/mol/angstrom", "Newton pair forces sum to zero per atom");
    }
}
} // namespace
