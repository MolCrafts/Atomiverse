// atv_perf run --case md.pair-colloid-cpu --threads 1 --artifacts snapshots
// Melt 37³ atoms at 0.0177 Å⁻³ with seed 20261029, 100 untimed 5 fs LJ steps.
// Compare tag % 3 types in metal units with LAMMPS 22 Jul 2025, pair_style
// colloid 8.5, neighbor 0.3 bin, run 0 pre yes post no (wheel 2025.7.22.4.0).
// AMD EPYC 9655, 50,653 atoms, one thread, best of five alternating samples.
// Four full force evaluations per sample took 0.129911 s native,
// 0.154317 s via Python Evaluate.run(frame) and 0.287076 s in LAMMPS.

#include <map>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_colloid.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s,
    {"md.pair-colloid-cpu", Backend::cpu, Scope::warm_e2e, "Ternary liquid of points and solid spheres", {"periodic"}})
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
        frame.span(kAtom_type)[i] = static_cast<int>(frame.span(kAtom_tag)[i] % 3);

    const std::map<std::pair<int, int>, cpu::PairColloid::Coefficient> coeffs{
        {{0, 0}, {1.4976, 3.4, 0, 0}},     {{0, 1}, {0.78, 1.8, 0, 1.6}},     {{0, 2}, {0.78, 1.8, 0, 2.2}},
        {{1, 1}, {0.4108, 1.2, 1.6, 1.6}}, {{1, 2}, {0.4108, 1.2, 1.6, 2.2}}, {{2, 2}, {0.4108, 1.2, 2.2, 2.2}}};
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    eval.set_evaluator(cpu::PairColloid{coeffs, liquid::kCutoff});
    eval.build();
    Timer timer(s, eval, frame, 4);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
