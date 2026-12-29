// atv_perf run --case md.dihedral-cosine-squared-restricted-cpu --size 36 --threads 1
// --steps 10 --warmup 1 --repeats 1 --artifacts snapshots
#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cpu/potentials/dihedral_cosine_squared_restricted.h"
#include "chain_melt.h"
#include "snapshot.h"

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
    // The preparation has no torsion barrier. Move only the incoming bead
    // of a nearly planar tuple before freezing the common snapshot.
    std::mt19937_64 rng(1287);
    std::uniform_real_distribution<double> jitter(-0.08, 0.08);
    for (int i = 0; i < n; ++i)
    {
        if (i % side >= side - 3)
            continue;
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto z = frame.span(kAtom_z);
        const auto x0 = x[i + 3], y0 = y[i + 3], z0 = z[i + 3];
        for (int trial = 0;; ++trial)
        {
            dihedral_geom::Geometry g;
            if (dihedral_geom::fill(
                    x[i], y[i], z[i], x[i + 1], y[i + 1], z[i + 1], x[i + 2], y[i + 2], z[i + 2], x[i + 3], y[i + 3],
                    z[i + 3], [&](double& a, double& b, double& c) { frame.box.min_image(a, b, c); }, g) &&
                std::abs(g.sin_phi) >= 0.05)
                break;
            if (trial == 1000)
                throw UsageError("could not prepare nonplanar chains");
            x[i + 3] = x0 + jitter(rng);
            y[i + 3] = y0 + jitter(rng);
            z[i + 3] = z0 + jitter(rng);
        }
        frame.add_dihedral(i, i + 1, i + 2, i + 3, i % 2);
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
