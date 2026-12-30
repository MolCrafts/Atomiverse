// atv_perf run --case component.angle.mm3-cpu --size 37 --threads 1 --steps 100
// Add --warmup 1 --repeats 1 --artifacts snapshots. Best of five alternating samples
// on one AMD EPYC 9655 thread. 50,653 beads, 47,915 angles, density 0.8, unshifted
// LJ cutoff 2.5, skin 0.3, all weights one. LAMMPS 22 Jul 2025 Update 4.
// 100 MM3 launches took 0.363177 s vs 0.245571 s for AngleMM3::compute(1, 1)
// with global energy and virial on the frozen snapshot.
// End-to-end, ten Python Evaluate.run calls took 0.578316 s vs 0.806643 s
// for ten run 0 pre yes post no calls on the same frozen snapshot.
#include "../md/snapshot.h"
#include "atomiverse/cpu/potentials/angle_mm3.h"
#include "bead_melt.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.angle.mm3-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Mixed MM3 bends in a periodic bead-spring melt",
                  {"periodic"}})
{
    cpu::Evaluate eval;
    auto frame = bead_melt(s, eval, [](cpu::Frame& beads, int i, int side) {
        if (i % side + 2 < side)
            beads.add_angle(i + 1, i + 2, i + 3, 1 + i % 2);
    });
    const int n = frame.nlocal();
    cpu::AngleMM3 angle{{0, 2.75, 4.125}, {0, std::numbers::pi / 2, 107.5 * std::numbers::pi / 180}};
    eval.set_evaluator_ref(angle);
    eval.build();
    Timer timer(s, eval, angle, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyAngle);
    s.metric("atoms", n, "atoms");
    s.metric("angle", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("bending", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite MM3 bending energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
