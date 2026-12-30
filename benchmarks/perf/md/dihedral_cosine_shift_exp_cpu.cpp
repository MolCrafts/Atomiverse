// atv_perf run --case md.dihedral-cosine-shift-exp-cpu --size 36 --threads 1
// --steps 10 --warmup 1 --repeats 1 --artifacts snapshots
// 46,656 beads, 42,768 torsions, density 0.8, unshifted LJ cutoff 2.5, skin 0.3,
// unit special weights. Best of five alternating batches of ten evaluations on
// one AMD EPYC 9655 thread. LAMMPS 22 Jul 2025 Update 4 used run 0 pre yes post no.
// Native 0.097579 s vs 0.629916 s. Python Evaluate.run 0.118053 s vs 0.622105 s.

#include "atomiverse/cpu/potentials/dihedral_cosine_shift_exp.h"
#include "chain_melt.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.dihedral-cosine-shift-exp-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Exponential shifted-cosine torsions on overlapping quadruplets in a chain melt",
                  {"periodic"}})
{
    const int side = s.size(36);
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
    for (int i = 3; i < n; ++i)
    {
        if (i % side >= 3)
            frame.add_dihedral(i - 3, i - 2, i - 1, i, (i - 3) % 2);
    }
    cpu::Evaluate eval;
    attach_lj(eval);
    constexpr double degree = std::numbers::pi / 180;
    eval.set_evaluator(cpu::DihedralCosineShiftExp{{2, 0.7}, {37 * degree, -61 * degree}, {2.5, -1.75}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("chains.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyDihedral);
    s.metric("atoms", n, "atoms");
    s.metric("dihedral", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("finite", energy < 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite torsion energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
