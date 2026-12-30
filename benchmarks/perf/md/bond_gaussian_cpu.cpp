// atv_perf run --case md.bond-gaussian-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 1
// Use --artifacts snapshots for the fixed melt. Join chains by tag, alternating types within each chain.
// 50,653 beads, 1,369 chains, density 0.8, unshifted LJ cutoff 2.5, skin 0.3, unit special weights.
// Best of five alternating samples on one AMD EPYC 9655 thread. LAMMPS 22 Jul 2025 Update 4.
// 100 launches over 49,284 bonds took 0.207111 s vs 0.254060 s on the Bond timer
// (bond_style gaussian, thermo 1, no integration, run 100 pre no after 100 warm-up steps).
// Ten Python Evaluate.run calls took 0.393923 s vs 1.086609 s for ten run 0 pre yes post no calls.

#include "atomiverse/cpu/potentials/bond_gaussian.h"
#include "chain_melt.h"
#include "snapshot.h"

#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.bond-gaussian-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Gaussian-mixture bonds on polymer chains in an LJ melt",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    cpu::md::MD melt;
    prepare_chain_melt(melt, frame, side);

    cpu::BondGaussian bond({{0.75, {{0.75, 0.375, 1.0}, {0.3125, 0.5, 1.625}}},
                            {0.9375, {{0.25, 0.35, 0.75}, {0.625, 0.45, 1.25}, {0.125, 0.5, 1.75}}}});
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator_ref(bond);
    eval.build();
    Timer timer(s, eval, bond, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("stretch", std::isfinite(energy) ? 0 : 1, 0, "count", "Finite bond energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
