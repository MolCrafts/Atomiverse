// atv_perf run --case md.bond-mm3-cpu --size 37 --steps 500 --threads 1 --warmup 1 --repeats 5
// Fixed snapshot (--artifacts), 50,653 beads, 49,284 bonds, metal units, 8 Å cutoff, 0.5 Å skin.
// LAMMPS 22 Jul 2025 Update 4, pair_style zero 8, bond_style mm3, thermo 1, no integration.
// Five alternating warmed samples (--repeats 1) on one AMD EPYC 9655 thread.
// Best 500 calls of the MM3 component 0.398880 s, LAMMPS Bond timer (run 500 pre no) 0.22385 s.
// Separate Python comparison on the same CPU model, one thread, best of five alternating batches.
// Ten Evaluate.run calls took 0.0773208 s and ten run 0 pre yes post no calls took 5.04278 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/bond_mm3.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "snapshot.h"

#include <cmath>
#include <numbers>
#include <random>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"md.bond-mm3-cpu", Backend::cpu, Scope::kernel, "MM3 stretching in a periodic polymer melt", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 12 || side > 1290)
        throw UsageError("choose a lattice side in [12,1290]");
    const int n = side * side * side;
    const double edge = std::cbrt(n / 0.8);
    const double spacing = edge / side;
    cpu::Frame beads(n);
    beads.box = cpu::Box::cubic(edge);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> velocity(0, std::numbers::sqrt2);
    for (int i = 0; i < n; ++i)
    {
        const int chain = i / side;
        const int layer = chain / side;
        beads.span(kAtom_tag)[i] = i;
        beads.span(kAtom_type)[i] = 0;
        beads.span(kAtom_mass)[i] = 1;
        beads.span(kAtom_x)[i] = ((i % side + chain) % side + .5) * spacing;
        beads.span(kAtom_y)[i] = (chain % side + .5) * spacing;
        beads.span(kAtom_z)[i] = (layer + .5) * spacing;
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            beads.span(key)[i] = velocity(rng);
    }
    const auto connect = [n, side](cpu::Frame& chain) {
        chain.rebuild_tag_index(0, n);
        for (int i = 0; i < n; ++i)
        {
            if (i % side != side - 1)
                chain.add_bond(i, i + 1, i % side % 2);
        }
    };
    connect(beads);

    cpu::md::MD melt;
    melt.set_units("lj");
    melt.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    melt.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.set_evaluator(cpu::BondHarmonic{{30, 30}, {spacing, spacing}});
    melt.build();
    atv_perf::advance(melt, beads, 100);

    // Transfer positions in tag order. The preparation run may sort the beads.
    constexpr double sigma = 1.45;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(edge * sigma);
    for (int i = 0; i < n; ++i)
    {
        const int tag = static_cast<int>(beads.span(kAtom_tag)[i]);
        frame.span(kAtom_tag)[tag] = tag;
        frame.span(kAtom_type)[tag] = 0;
        frame.span(kAtom_mass)[tag] = 2.5;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[tag] = beads.span(key)[i] * sigma;
    }
    connect(frame);

    cpu::BondMM3 stretch{{2, 3.5}, {1.5, 1.6}};
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{8., 0.5});
    eval.set_evaluator_ref(stretch);
    eval.build();
    Timer timer(s, eval, stretch, frame, s.steps(500));
    timer.warmup();
    timer.measure();
    s.artifact("mm3.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "eV");
    s.check_invariant("stretch", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Positive stretch energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/Å", "Zero net force per atom");
    }
}
} // namespace
