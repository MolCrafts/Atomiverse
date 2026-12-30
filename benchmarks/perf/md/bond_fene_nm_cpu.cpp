// atv_perf run --case md.bond-fene-nm-cpu --size 36 --threads 1 --steps 10
// --warmup 1 --repeats 1 --artifacts snapshots. Alternate five samples of ten calls.
// 46,656 beads in 1,296 chains at density 0.8, LJ cutoff 2.5, skin 0.3, weights 0/1/1.
// One AMD EPYC 9655 thread, LAMMPS 22 Jul 2025 Update 4 run 0 pre yes post no.
// Best native 0.205986 s vs 0.652938 s. Python Evaluate.run 0.203345 s vs 0.555837 s.

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_fene_nm.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "snapshot.h"

#include <cmath>
#include <random>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.bond-fene-nm-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Alternating generalized FENE bonds in a periodic LJ melt",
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
    std::normal_distribution<double> velocity;
    // Stagger open chains across the boundary, with the direction alternating by layer.
    for (int i = 0; i < n; ++i)
    {
        const int chain = i / side;
        const int layer = chain / side;
        const double along = ((i % side + chain) % side + 0.5) * spacing;
        const double across = (chain % side + 0.5) * spacing;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = layer % 2 ? along : across;
        frame.span(kAtom_y)[i] = layer % 2 ? across : along;
        frame.span(kAtom_z)[i] = (layer + 0.5) * spacing;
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
    frame.build_special_list();

    const auto attach = [](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        driver.set_evaluator(cpu::BondFeneNM{{30, 18}, {1.5, 1.8}, {1, 0.7}, {1, 1.2}, {14, 9.5}, {7, 4.25}});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        pair.set_special_bonds(0, 1, 1);
        driver.set_evaluator(std::move(pair));
    };
    cpu::md::MD melt;
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.001});
    melt.build();
    atv_perf::advance(melt, frame, 100);

    cpu::Evaluate eval;
    attach(eval);
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("bond_energy", std::isfinite(energy) && energy > 0 ? 0 : 1, 0, "count",
                      "Finite stretched chains");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
