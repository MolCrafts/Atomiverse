// atv_perf run --case component.angle.cross-cpu --size 37 --threads 1 --steps 200 --warmup 1 --repeats 1 --artifacts snapshots
// Frozen melt of 50,653 beads, 47,915 angles at density 0.8, unshifted LJ cutoff 2.5, skin 0.3, unit special weights.
// Best of five alternating samples after warm-up on one AMD EPYC 9655 thread against LAMMPS 22 Jul 2025 Update 4.
// 200 AngleCross launches took 0.231597 s vs 0.454914 s for AngleCross::compute(1, 1) with global energy and virial.
// On the same snapshot, ten Python Evaluate.run calls took 0.243485 s vs 0.691497 s for ten run 0 pre yes post no calls.

#include "../md/chain_melt.h"
#include "../md/snapshot.h"
#include "atomiverse/cpu/potentials/angle_cross.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.angle.cross-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Coupled stretches and bends in a frozen periodic chain melt",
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
        if (i % side < side - 2)
            frame.add_angle(i, i + 1, i + 2, i % 2);
    }

    constexpr double degree = std::numbers::pi / 180;
    cpu::AngleCross cross{{3.25, -1.4}, {-1.75, 0.75}, {2.625, -0.9},
                          {1.05, 1.21}, {1.37, 1.13},  {107 * degree, 95 * degree}};
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator_ref(cross);
    eval.build();
    Timer timer(s, eval, cross, frame, s.steps(200));
    timer.warmup();
    timer.measure();
    s.artifact("chains.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergy);
    const double angle = frame.meta.get(kEnergyAngle);
    s.metric("atoms", n, "atoms");
    s.metric("angle", angle, "lj");
    s.metric("potential", energy, "lj");
    s.check_invariant("finite", std::isfinite(angle) && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite energies");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
