// atv_perf run --case md.improper-cosine-squared-cpu --size 36 --threads 1 --steps 10
// Add --warmup 1 --repeats 1 --artifacts snapshots. Alternate five warmed samples.
// 46,656 beads, 1,296 chains, 42,768 impropers, density 0.8, unshifted LJ cutoff 2.5,
// skin 0.3, unit pair weights. LAMMPS 22 Jul 2025 Update 4, run 0 pre yes post no.
// Best ten calls on one AMD EPYC 9655 thread, native 0.105018 s vs 0.766268 s,
// Python Evaluate.run 0.332561 s vs 0.762895 s.

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/improper_cosine_squared.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.improper-cosine-squared-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Cosine-squared impropers on polymer chains in an LJ melt",
                  {"periodic"}})
{
    const int side = s.size(36);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    cpu::md::MD melt;
    equilibrate_chains(frame, melt, side);

    for (int i = 0; i < n; ++i)
    {
        if (i % side < side - 3)
            frame.add_improper(i, i + 1, i + 2, i + 3, i % 2);
    }
    cpu::Evaluate eval;
    attach_liquid(eval);
    eval.set_evaluator(cpu::ImproperCosineSquared{{2, 3.25}, {0, 27 * std::numbers::pi / 180}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyImproper);
    s.metric("atoms", n, "atoms");
    s.metric("improper", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("improper", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count",
                      "Positive finite improper energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
