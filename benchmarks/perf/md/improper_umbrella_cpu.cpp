// atv_perf run --case md.improper-umbrella-cpu --size 37 --steps 10 --threads 1
// Add --warmup 1 --repeats 1 --artifacts snapshots. Use the reported edge and melt.csv.
// 50,653 beads, 46,546 impropers, density 0.8, unshifted LJ cutoff 2.5, skin 0.3, unit special weights.
// Best of five alternating batches, one AMD EPYC 9655 thread, ten calls per batch.
// LAMMPS 22 Jul 2025 Update 4, run 0 pre yes post no, thermo pe epair eimp and virial.
// Native 0.241684 s and Python Evaluate.run 0.382824 s vs 0.823100 s for LAMMPS.

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "snapshot.h"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.improper-umbrella-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Ordered umbrella impropers on polymer chains in an LJ melt",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    const double edge = std::cbrt(n / 0.8);
    const double spacing = edge / side;
    cpu::Frame initial(n);
    initial.box = cpu::Box::cubic(edge);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> velocity(0, std::numbers::sqrt2);
    for (int i = 0; i < n; ++i)
    {
        const int chain = i / side;
        const int layer = chain / side;
        initial.span(kAtom_tag)[i] = i;
        initial.span(kAtom_type)[i] = 0;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_x)[i] = ((i % side + chain) % side + .5) * spacing;
        initial.span(kAtom_y)[i] = (chain % side + .5) * spacing;
        initial.span(kAtom_z)[i] = (layer + .5) * spacing;
        initial.span(kAtom_vx)[i] = velocity(rng);
        initial.span(kAtom_vy)[i] = velocity(rng);
        initial.span(kAtom_vz)[i] = velocity(rng);
    }
    initial.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % side != side - 1)
            initial.add_bond(i, i + 1, i % side % 2);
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
    atv_perf::advance(melt, initial, 100);
    // Freeze one Frame in tag order. The bonds and velocities were only
    // needed to prepare the melt, and are absent from the timed input.
    cpu::Frame frame(n);
    frame.box = initial.box;
    const auto tag = initial.span(kAtom_tag);
    for (int row = 0; row < n; ++row)
    {
        const auto i = static_cast<std::size_t>(tag[row]);
        frame.span(kAtom_tag)[i] = tag[row];
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = initial.span(key)[row];
    }
    frame.rebuild_tag_index(0, n);
    // Consecutive quadruplets along each short chain, including wrapped ones.
    for (int i = 0; i < n; ++i)
    {
        if (i % side < side - 3)
            frame.add_improper(i, i + 1, i + 2, i + 3, i % 2);
    }

    cpu::Evaluate eval;
    attach(eval);
    eval.set_evaluator(cpu::ImproperUmbrella{{1.5, 2.25}, {0., 37 * std::numbers::pi / 180}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyImproper);
    s.metric("atoms", n, "atoms");
    s.metric("edge", edge, "lj");
    s.metric("impropers", (side - 3) * side * side, "tuples");
    s.metric("improper", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("inversion", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite umbrella energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
