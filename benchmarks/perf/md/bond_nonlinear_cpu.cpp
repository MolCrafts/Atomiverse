// atv_perf run --case md.bond-nonlinear-cpu --size 37 --steps 500 --threads 1 --warmup 1 --repeats 1
// Use --artifacts snap for the fixed melt of 50,653 beads and 49,284 alternating bonds at density 0.8.
// Unshifted LJ cutoff 2.5, skin 0.3, all special weights one. Best of five alternating warm samples
// on one AMD EPYC 9655 thread against LAMMPS 22 Jul 2025 Update 4 with energy and virial requested.
// 500 nonlinear bond calls took 0.155245 s. The Bond timer gave 0.211190 s (thermo 1, run 500 pre no,
// no integration). Separately, ten Python Evaluate.run calls took 0.144393 s and ten preloaded
// run 0 pre yes post no calls took 0.822528 s.
#include "atomiverse/cpu/potentials/bond_nonlinear.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.bond-nonlinear-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Nonlinear springs in a periodic LJ chain melt",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    cpu::md::MD melt;
    prepare_chain_melt(melt, frame, side);

    cpu::BondNonlinear stretch{{2, 3.5}, {1., 1.125}, {1.5, 1.75}};
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator_ref(stretch);
    eval.build();
    Timer timer(s, eval, stretch, frame, s.steps(500));
    timer.warmup();
    timer.measure();
    s.artifact("nonlinear.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("stretch", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Positive stretch energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
