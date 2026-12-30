// atv_perf run --case md.angle-cosine-shift-exp-cpu --size 37 --steps 10 --threads 1
// --warmup 1 --repeats 5 --artifacts snapshots --json result.json
// 50,653 beads in 1,369 periodic chains, 47,915 alternating bends, density 0.8,
// unshifted LJ cutoff 2.5, skin 0.3, unit special weights. One AMD EPYC 9655
// thread, best of five warmed batches of ten calls on the same frozen melt.
// Native 0.143874 s. Python Evaluate.run 0.371263 s alternating with LAMMPS
// 22 Jul 2025 Update 4 run 0 pre yes post no 0.979591 s.

#include "atomiverse/cpu/potentials/angle_cosine_shift_exp.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.angle-cosine-shift-exp-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Exponentially shaped cosine bends in a chain melt",
                  {"periodic"}})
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
        if (i % side + 2 < side)
            frame.add_angle(i, i + 1, i + 2, i % 2);
    }

    cpu::Evaluate eval;
    attach_lj(eval);
    constexpr double rad = std::numbers::pi / 180;
    eval.set_evaluator(cpu::AngleCosineShiftExp{{5, 3.25}, {107 * rad, 119 * rad}, {0.0009, 8}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("chains.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyAngle);
    s.metric("atoms", n, "atoms");
    s.metric("angle", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("finite", energy < 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite bending energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
