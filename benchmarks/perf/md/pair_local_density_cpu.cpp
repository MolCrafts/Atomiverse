// atv_perf run --case md.pair-local-density-cpu --size 37 --threads 1 --warmup 1 --repeats 1 --artifacts snapshots
// Binary liquid at 0.0177 Å⁻³, seed 20261029, 100 untimed 5 fs steps, types by tag parity.
// LAMMPS 22 Jul 2025 update 4, metal units, local/density with the same windows and
// snapshot, neighbor 0.3 bin, run 0 pre yes post no. Best of five alternating trials
// on AMD EPYC 9655, 50,653 atoms, one thread each. Native Evaluate 47.243 ms vs
// LAMMPS 87.985 ms. Python Evaluate.run(frame) 46.314 ms vs LAMMPS 87.305 ms.

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_local_density.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.pair-local-density-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Binary liquid with type-selective local density",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    melt.set_integrator(cpu::md::VelocityVerlet{0.005});
    melt.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    melt.build();
    atv_perf::advance(melt, frame, 100);
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
        frame.span(kAtom_type)[i] = static_cast<int>(frame.span(kAtom_tag)[i] % 2);

    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    eval.set_evaluator(cpu::PairLocalDensity({{3.4, 8.5, {0}, {1}, 0, 48, {0, -.021, -.012, .008, .05}},
                                              {3., 7.5, {1}, {0}, 0, 48, {.01, -.016, .003, .024, .06}}}));
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    double force_sq = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
        {
            const double force = frame.span(key)[i];
            sum += force;
            force_sq += force * force;
        }
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
    s.check_invariant("cross pairs", force_sq > 0 ? 0 : 1, 0, "", "Unlike types produce nonzero gradients");
}
} // namespace
