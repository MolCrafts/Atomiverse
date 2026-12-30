// atv_perf run --case component.dihedral.helix-cpu --size 36 --threads 1 --warmup 1
// --steps 1 --repeats 1 --artifacts snapshots. Best of five alternating runs.
// 46,656 beads, 42,768 torsions, density 0.8, unshifted LJ cutoff 2.5, skin 0.3,
// unit special weights. AMD EPYC 9655, one active thread each, load 223–228.
// Native 0.014462 s, Python Evaluate.run 0.026620 s, LAMMPS 22 Jul 2025 Update 4
// run 0 pre yes post no 0.120058 s on the same snapshot after one warm-up.

#include "../md/snapshot.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_helix.h"
#include "host.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.dihedral.helix-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Helical torsions on overlapping quadruplets in a polymer melt",
                  {"periodic"}})
{
    const int side = s.size(36);
    auto frame = component::liquid(side);
    const int n = frame.nlocal();
    const double spacing = std::cbrt(1.0 / 0.8);
    // Stagger the chain starts so that bonded legs cross periodic faces.
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += side)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            auto* begin = frame.span(key).data() + i;
            std::rotate(begin, begin + (i / side) % side, begin + side);
        }
        for (int j = i; j + 1 < i + side; ++j)
        {
            frame.add_bond(j, j + 1, 0);
            if (j + 3 < i + side)
                frame.add_dihedral(j, j + 1, j + 2, j + 3, j % 2);
        }
    }
    const auto attach = [spacing](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        driver.set_evaluator(std::move(pair));
        driver.set_evaluator(cpu::BondHarmonic{{30}, {spacing}});
    };
    cpu::md::MD melt;
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.build();
    atv_perf::advance(melt, frame, 100);

    cpu::Evaluate eval;
    attach(eval);
    eval.set_evaluator(cpu::DihedralHelix{{0.73, -0.32}, {-0.28, 0.57}, {0.41, -0.19}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(1));
    timer.warmup();
    timer.measure();
    s.artifact("helix.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyDihedral);
    s.metric("atoms", n, "atoms");
    s.metric("dihedrals", side * side * (side - 3), "tuples");
    s.metric("dihedral", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("finite", std::isfinite(energy) && energy != 0 ? 0 : 1, 0, "count", "Nonzero torsion energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        auto force = component::values(frame, key);
        s.check_invariant(key.key, std::accumulate(force.begin(), force.end(), 0.) / n, 1e-10, "lj",
                          "Zero net force per atom");
    }
}
} // namespace
