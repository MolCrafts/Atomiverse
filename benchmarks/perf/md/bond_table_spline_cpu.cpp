// atv_perf run --case md.bond-table-spline-cpu --size 37 --steps 20 --threads 1 --warmup 1 --repeats 5
// Seed 20261029, 100 untimed steps at density 0.8. Unshifted LJ cutoff 2.5, skin 0.3, all pair weights one.
// 50,653 beads, 49,284 alternating bonds. AMD EPYC 9655, one thread. Best of five alternating samples.
// LAMMPS 22 Jul 2025 Update 4, run 0 pre yes post no on the exported snapshot.
// Native (20 calls, alternating --repeats 1) 0.211546 s vs 1.592960 s.
// Python Evaluate.run (10 calls) 0.140832 s vs 0.774871 s.
#include "atomiverse/cpu/potentials/bond_table.h"
#include "chain_melt.h"
#include "snapshot.h"

#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.bond-table-spline-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Cubic bond tables on polymer chains in an LJ melt",
                  {"periodic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    cpu::md::MD melt;
    cpu::Evaluate eval;
    prepare_chain_melt(melt, frame, side);
    attach_lj(eval);

    frame.rebuild_tag_index(0, n);
    const auto& rows = frame.meta.get(cpu::kTagIndex);
    for (int tag = 0; tag < n; ++tag)
    {
        if (tag % side == side - 1)
            continue;
        const int i = rows.at(tag);
        const int j = rows.at(tag + 1);
        double dx = frame.span(kAtom_x)[i] - frame.span(kAtom_x)[j];
        double dy = frame.span(kAtom_y)[i] - frame.span(kAtom_y)[j];
        double dz = frame.span(kAtom_z)[i] - frame.span(kAtom_z)[j];
        frame.box.min_image(dx, dy, dz);
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(r >= 0.5 && r <= 2.5))
            throw UsageError("equilibrated bond outside the input table");
    }

    std::vector<std::vector<double>> radii(2);
    std::vector<std::vector<double>> energies(2);
    std::vector<std::vector<double>> forces(2);
    std::vector<std::optional<std::array<double, 2>>> slopes;
    for (int t = 0; t < 2; ++t)
    {
        const double k = 30 + 10 * t;
        slopes.emplace_back(std::array{-2 * k - 6, -2 * k - 54});
        for (int j = 0; j <= 200; ++j)
        {
            const double r = 0.5 + 0.01 * j;
            const double d = r - 1;
            radii[t].push_back(r);
            energies[t].push_back(d * d * (k + 2 * d * d));
            forces[t].push_back(-2 * d * (k + 4 * d * d));
        }
    }
    eval.set_evaluator(cpu::BondTable{radii, energies, forces, 1024, slopes, "spline"});
    eval.build();
    Timer timer(s, eval, frame, s.steps(20));
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto energy = frame.meta.get(kEnergyBond);
    s.metric("atoms", n, "atoms");
    s.metric("bond", energy, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("stretch", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count",
                      "Equilibrated chains store energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "lj", "Zero net force per atom");
    }
}
} // namespace
