// atv_perf run --case component.dihedral.table-cut-cpu --size 37 --steps 100 --threads 1
// Add --warmup 1 --repeats 1 --artifacts snapshot. Best of five alternating samples,
// one AMD EPYC 9655 thread, 50,653 beads, 46,546 torsions, density 0.8, LJ cutoff 2.5,
// skin 0.3, all weights one. LAMMPS 22 Jul 2025 Update 4, same frozen coordinates.
// 100 launches took 0.770771 s vs 0.605551 s for DihedralTableCut::compute(1, 1).
// Five Python Evaluate.run calls took 0.105336 s vs 0.403479 s for five run 0 pre yes post no.
#include "../md/snapshot.h"
#include "atomiverse/cpu/potentials/dihedral_table_cut.h"
#include "bead_melt.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.dihedral.table-cut-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Angle-weighted spline torsions in a periodic bead-spring melt",
                  {"periodic"}})
{
    cpu::Evaluate eval;
    auto frame = bead_melt(s, eval, [](cpu::Frame& beads, int i, int side) {
        if (i % side + 3 < side)
            beads.add_dihedral(i + 1, i + 2, i + 3, i + 4, i % 2);
    });
    const int n = frame.nlocal();
    constexpr double rad = std::numbers::pi / 180;
    std::vector<double> x;
    std::vector<double> first;
    std::vector<double> second;
    for (int i = 0; i < 32; ++i)
    {
        const double phi = i * 2 * std::numbers::pi / 32;
        x.push_back(phi);
        first.push_back(1.7 + .43 * std::cos(phi) + .29 * std::sin(phi) - .14 * std::cos(2 * phi));
        second.push_back(.8 + .17 * std::cos(2 * phi) - .38 * std::sin(phi));
    }
    cpu::DihedralTableCut torsion{
        {x, x}, {first, second}, {{}, {}}, 128, {.73, 1.15}, {95 * rad, 85 * rad}, {160 * rad, 165 * rad}, true};
    eval.set_evaluator_ref(torsion);
    eval.build();
    Timer timer(s, eval, torsion, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.artifact("melt.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergyDihedral);
    s.metric("atoms", n, "atoms");
    s.metric("dihedral", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("torsion", energy != 0 && std::isfinite(energy) ? 0 : 1, 0, "count",
                      "Finite weighted torsion energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
