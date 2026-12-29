// atv_perf run --case component.angle.mm3-cpu --size 37 --threads 1 --steps 100
// Add --warmup 1 --repeats 1 --artifacts snapshots. Best of five alternating samples
// on one AMD EPYC 9655 thread. 50,653 beads, 47,915 angles, density 0.8, unshifted
// LJ cutoff 2.5, skin 0.3, all weights one. LAMMPS 22 Jul 2025 Update 4.
// 100 MM3 launches took 0.363177 s vs 0.245571 s for AngleMM3::compute(1, 1)
// with global energy and virial on the frozen snapshot.
// End-to-end, ten Python Evaluate.run calls took 0.578316 s vs 0.806643 s
// for ten run 0 pre yes post no calls on the same frozen snapshot.
#include "../core/timer.h"
#include "../md/snapshot.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_mm3.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>
#include <numbers>
#include <random>
#include <utility>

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
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    const double edge = std::cbrt(n / 0.8);
    const double spacing = edge / side;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(edge);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> velocity(0, std::numbers::sqrt2);
    for (int i = 0; i < n; ++i)
    {
        const int chain = i / side;
        const int layer = chain / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = ((i % side + chain) % side + .5) * spacing;
        frame.span(kAtom_y)[i] = (chain % side + .5) * spacing;
        frame.span(kAtom_z)[i] = (layer + .5) * spacing;
        frame.span(kAtom_vx)[i] = velocity(rng);
        frame.span(kAtom_vy)[i] = velocity(rng);
        frame.span(kAtom_vz)[i] = velocity(rng);
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % side + 1 < side)
            frame.add_bond(i + 1, i + 2, 1);
        if (i % side + 2 < side)
            frame.add_angle(i + 1, i + 2, i + 3, 1 + i % 2);
    }

    const auto attach = [spacing](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        driver.set_evaluator(std::move(pair));
        driver.set_evaluator(cpu::BondHarmonic{{0, 30}, {0, spacing}});
    };
    cpu::md::MD melt;
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.build();
    atv_perf::advance(melt, frame, 100);

    cpu::AngleMM3 angle{{0, 2.75, 4.125}, {0, std::numbers::pi / 2, 107.5 * std::numbers::pi / 180}};
    cpu::Evaluate eval;
    attach(eval);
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
