// atv_perf run --case md.improper-{distance,squared-distance}-harmonic-cpu
// --size 37 --steps 10 --threads 1 --warmup 1 --repeats 1 --artifacts snapshots
// 50,653 beads, 46,546 impropers, density 0.8, unshifted LJ cutoff 2.5, skin 0.3,
// unit special weights. Best of five alternating batches of ten calls on one
// AMD EPYC 9655 thread. LAMMPS 22 Jul 2025 Update 4 used run 0 pre yes post no.
// Signed distance, native 0.133390 s, Python Evaluate.run 0.131450 s, LAMMPS 0.735130 s.
// Squared distance, native 0.176576 s, Python Evaluate.run 0.201986 s, LAMMPS 1.065136 s.
// atv_perf run --case component.improper.{distance,squared-distance}-harmonic-cpu
// --size 37 --steps 100 --threads 1 --warmup 1 --repeats 1 on the same frozen melt.
// Best of five alternating samples on one AMD EPYC 9655 thread. LAMMPS 22 Jul 2025
// Update 4 Bond timer, impropers only, thermo 1, run 100 pre no, no integration.
// Signed distance took 0.229060 s vs 0.776300 s, squared distance 0.223640 s vs 0.506100 s.

#include "atomiverse/cpu/potentials/improper_distance_harmonic.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using Coordinate = cpu::ImproperDistanceHarmonic::Coordinate;

void distance_melt(Session& s, Coordinate coordinate, Scope scope)
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    {
        cpu::Frame beads(n);
        cpu::md::MD melt;
        prepare_chain_melt(melt, beads, side);
        frame.box = beads.box;
        for (int row = 0; row < n; ++row)
        {
            const int i = static_cast<int>(beads.span(kAtom_tag)[row]);
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_mass)[i] = 1;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                frame.span(key)[i] = beads.span(key)[row];
        }
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % side < side - 3)
            frame.add_improper(i, i + 1, i + 2, i + 3, i % 2);
    }

    const bool squared = coordinate == Coordinate::squared_distance;
    cpu::ImproperDistanceHarmonic improper{
        {1.75, 2.25}, {squared ? .140625 : .375, squared ? .0625 : -.25}, coordinate};
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator_ref(improper);
    eval.build();
    auto timer =
        scope == Scope::kernel ? Timer(s, eval, improper, frame, s.steps(100)) : Timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyImproper);
    s.metric("atoms", n, "atoms");
    s.metric("edge", std::cbrt(n / 0.8), "lj");
    s.metric("impropers", (side - 3) * side * side, "tuples");
    s.metric("improper", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("finite", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite improper energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}

ATV_PERF_CASE(s, {"component.improper.distance-harmonic-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Signed height improper term in a chain melt",
                  {"periodic"}})
{
    distance_melt(s, Coordinate::distance, Scope::kernel);
}
ATV_PERF_CASE(s, {"component.improper.squared-distance-harmonic-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Squared height improper term in a chain melt",
                  {"periodic"}})
{
    distance_melt(s, Coordinate::squared_distance, Scope::kernel);
}
ATV_PERF_CASE(s, {"md.improper-distance-harmonic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Signed height impropers in a chain melt",
                  {"periodic"}})
{
    distance_melt(s, Coordinate::distance, Scope::warm_e2e);
}
ATV_PERF_CASE(s, {"md.improper-squared-distance-harmonic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Squared height impropers in a chain melt",
                  {"periodic"}})
{
    distance_melt(s, Coordinate::squared_distance, Scope::warm_e2e);
}
} // namespace
