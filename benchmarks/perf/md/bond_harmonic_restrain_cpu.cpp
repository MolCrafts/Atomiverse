// atv_perf run --case md.bond-harmonic-restrain-cpu --size 36 --threads 1 --steps 10
// Add --warmup 1 --repeats 1 --artifacts snapshots. Alternate the programs.
// 46,656 beads, density 0.8, unshifted LJ cutoff 2.5, skin 0.3, all pair weights one.
// Best of five warmed samples on one AMD EPYC 9655 thread, ten evaluations per sample.
// LAMMPS 22 Jul 2025 Update 4 repeated run 0 pre yes post no ten times per sample.
// Native 0.255148 s vs 0.985292 s. Python Evaluate.run 0.499013 s vs 1.026666 s.

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/bond_harmonic_restrain.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.bond-harmonic-restrain-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Initial-distance restraints on polymer chains in an LJ melt",
                  {"periodic"}})
{
    const int side = s.size(36);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    cpu::md::MD melt;
    equilibrate_chains(frame, melt, side);
    cpu::Frame reference(frame);
    atv_perf::advance(melt, frame, 10);

    cpu::Evaluate eval;
    attach_liquid(eval);
    eval.set_evaluator(cpu::BondHarmonicRestrain{{2, 3.5}});
    eval.build();
    eval.run(reference);
    s.artifact("reference.csv", [&](std::ostream& out) { write_snapshot(out, reference); });
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("displaced.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("stretch", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count",
                      "Displaced chains store energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
