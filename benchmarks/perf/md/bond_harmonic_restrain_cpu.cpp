// atv_perf run --case md.bond-harmonic-restrain-cpu --size 36 --threads 1 --steps 10
// Add --warmup 1 --repeats 1 --artifacts snapshots. Alternate the programs.
// 46,656 beads, density 0.8, unshifted LJ cutoff 2.5, skin 0.3, all pair weights one.
// Best of five warmed samples on one AMD EPYC 9655 thread, ten evaluations per sample.
// LAMMPS 22 Jul 2025 Update 4 repeated run 0 pre yes post no ten times per sample.
// Native 0.255148 s vs 0.985292 s. Python Evaluate.run 0.499013 s vs 1.026666 s.

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic_restrain.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "snapshot.h"

#include <cmath>
#include <numbers>
#include <random>
#include <utility>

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
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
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
        if (i % side != side - 1)
            frame.add_bond(i, i + 1, i % side % 2);
    }

    cpu::md::MD melt;
    const auto attach = [](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        driver.set_evaluator(std::move(pair));
    };
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.set_evaluator(cpu::BondHarmonic{{30, 30}, {spacing, spacing}});
    melt.build();
    atv_perf::advance(melt, frame, 100);
    cpu::Frame reference(frame);
    atv_perf::advance(melt, frame, 10);

    cpu::Evaluate eval;
    attach(eval);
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
