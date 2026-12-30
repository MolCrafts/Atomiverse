// atv_perf run --case md.dihedral-cosine-squared-restricted-cpu --size 36 --threads 1
// --steps 10 --warmup 1 --repeats 1 --artifacts snapshots
// 46,656 beads, 42,768 torsions, density 0.8, unshifted LJ cutoff 2.5, skin 0.3,
// unit special weights. Best of five alternating batches of ten evaluations,
// one AMD EPYC 9655 thread. LAMMPS 22 Jul 2025 Update 4 used run 0 pre yes post no.
// Native 0.240450 s vs 0.963387 s. Python Evaluate.run 0.301797 s vs 0.761070 s.

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/dihedral_cosine_squared_restricted.h"
#include "chain_melt.h"
#include "snapshot.h"

#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.dihedral-cosine-squared-restricted-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Restricted torsions on overlapping quadruplets in a chain melt",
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
    // The melt has no bending or torsion barrier. Condition both angles
    // before freezing the snapshot. Keep |sin| >= 0.1 to avoid roundoff
    // amplification in projections onto nearly degenerate planes.
    std::mt19937_64 rng(1287);
    std::uniform_real_distribution<double> jitter(-0.2, 0.2);
    for (int i = 2; i < n; ++i)
    {
        const int bead = i % side;
        if (bead < 2)
            continue;
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        const auto bond = [&](int j) {
            Vec3 r{x[j] - x[j - 1], y[j] - y[j - 1], z[j] - z[j - 1]};
            frame.box.min_image(r.x(), r.y(), r.z());
            return r.normalized();
        };
        const auto middle = bond(i - 1);
        const auto normal = bead == 2 ? Vec3::zeros() : bond(i - 2).cross(middle).normalized();
        const Vec3 original{x[i], y[i], z[i]};
        for (int trial = 0;; ++trial)
        {
            const auto next = middle.cross(bond(i));
            if (next.norm() >= 0.1 && (bead == 2 || normal.cross(next.normalized()).norm() >= 0.1))
                break;
            if (trial == 1000)
                throw UsageError("could not prepare nonplanar chains");
            x[i] = original.x() + jitter(rng);
            y[i] = original.y() + jitter(rng);
            z[i] = original.z() + jitter(rng);
        }
        if (bead >= 3)
            frame.add_dihedral(i - 3, i - 2, i - 1, i, (i - 3) % 2);
    }
    cpu::Evaluate eval;
    attach_lj(eval);
    eval.set_evaluator(
        cpu::DihedralCosineSquaredRestricted{{2, 0.7}, {2 * std::numbers::pi / 3, 37 * std::numbers::pi / 180}});
    eval.build();
    Timer timer(s, eval, frame, s.steps(10));
    timer.warmup();
    timer.measure();
    s.artifact("chains.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyDihedral);
    s.metric("atoms", n, "atoms");
    s.metric("dihedral", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("finite", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count", "Finite torsion energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
