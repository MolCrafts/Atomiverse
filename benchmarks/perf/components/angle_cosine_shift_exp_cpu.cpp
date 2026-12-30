// atv_perf run --case component.angle.cosine-shift-exp-cpu --size 37 --steps 100 --threads 1
// --warmup 1 --repeats 1 --artifacts snapshots --json result.json
// 50,653 beads in 1,369 periodic chains, 47,915 alternating bends, density 0.8,
// unshifted LJ cutoff 2.5, skin 0.3, unit special weights. Five alternating
// samples on one AMD EPYC 9655 thread against LAMMPS 22 Jul 2025 Update 4.
// With global energy and virial, 100 angle launches took 0.101697 s vs 0.132002 s
// for 100 calls to the cosine/shift/exp angle compute(1, 1) on the frozen melt.
// Separately, ten Python Evaluate.run calls took 0.279687 s vs 0.773161 s
// for ten run 0 pre yes post no calls on the same frozen melt.

#include "../md/chain_melt.h"
#include "../md/snapshot.h"
#include "atomiverse/cpu/potentials/angle_cosine_shift_exp.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.angle.cosine-shift-exp-cpu",
                  Backend::cpu,
                  Scope::kernel,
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
        // Keep the frozen positions in tag order and discard the preparation bonds.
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

    constexpr double rad = std::numbers::pi / 180;
    cpu::AngleCosineShiftExp angle{{5, 3.25}, {107 * rad, 119 * rad}, {0.0009, 8}};
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator_ref(angle);
    eval.build();
    Timer timer(s, eval, angle, frame, s.steps(100));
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
