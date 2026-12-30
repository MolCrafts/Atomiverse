// atv_perf run --case component.improper.distance-cpu --size 37 --threads 1 --steps 100
// Add --warmup 1 --repeats 1 --artifacts snapshots. Best of five alternating samples
// on one AMD EPYC 9655 thread. Frozen melt of 50,653 beads with 46,546 impropers,
// density 0.8, unshifted LJ cutoff 2.5, skin 0.3 and unit special weights.
// 100 launches took 0.114552 s vs 0.359470 s for LAMMPS 22 Jul 2025 Update 4
// ImproperDistance::compute(1, 1). Ten Python Evaluate.run calls took 0.251773 s
// vs 0.696736 s for ten run 0 pre yes post no calls with the same observables.
#include "../core/timer.h"
#include "../md/lj_liquid.h"
#include "../md/snapshot.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/improper_distance.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <cmath>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.improper.distance-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Two distance impropers in a periodic bead-spring melt",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    auto frame = liquid::make_liquid(side, 0.8, false);
    const int n = frame.nlocal();
    const double spacing = std::cbrt(n / 0.8) / side;
    // Convert the shared lattice start to unit masses and reduced T = 2.
    const double speed = std::sqrt(liquid::kMass * liquid::kUnits.kinetic_energy.scale() /
                                   (liquid::kUnits.boltzmann_constant() * liquid::kTemperature));
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_mass)[i] = 1;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            frame.span(key)[i] *= speed;
        // Stagger the open chains so some tuples cross the periodic seam.
        frame.span(kAtom_z)[i] = ((i % side + i / side) % side + .5) * spacing;
        if (i % side + 1 < side)
            frame.add_bond(i, i + 1, 1);
        if (i % side + 3 < side)
            frame.add_improper(i, i + 1, i + 2, i + 3, 1 + i % 2);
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

    cpu::ImproperDistance term{{0, 2.75, 0.625}, {0, 1.125, 3.25}};
    cpu::Evaluate eval;
    attach(eval);
    eval.set_evaluator_ref(term);
    eval.build();
    Timer timer(s, eval, term, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyImproper);
    s.metric("atoms", n, "atoms");
    s.metric("improper", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("height", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite out-of-plane energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
