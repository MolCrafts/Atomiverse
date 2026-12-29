// atv_perf run --case md.pair-table-spline-cpu --threads 1 --artifacts snapshots
// Seed 20261029, 37³ atoms, 100 untimed 5 fs steps. Assign types by tag parity.
// Compare the same coordinates in metal units with LAMMPS 22 Jul 2025,
// table spline 2048, RSQ from 2 Å, run 0 pre yes post no. See results.csv.

#include <cmath>
#include <map>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_table.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s,
    {"md.pair-table-spline-cpu", Backend::cpu, Scope::warm_e2e, "Binary liquid with cubic pair tables", {"periodic"}})
{
    const int side = s.size(37);
    if (side < 5 || side > 1290)
        throw UsageError("choose a lattice side in [5,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    cpu::md::MD melt;
    melt.set_units("metal");
    melt.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    melt.set_integrator(cpu::md::VelocityVerlet{0.005});
    melt.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    melt.build();
    atv_perf::advance(melt, frame, 100);
    const int n = frame.nlocal();
    for (int i = 0; i < n; ++i)
        frame.span(kAtom_type)[i] = static_cast<int>(frame.span(kAtom_tag)[i] % 2);

    constexpr int nodes = 2048;
    std::map<std::pair<int, int>, cpu::PairTable::Samples> tables;
    auto add = [&](int i, int j, double epsilon, double sigma, double cutoff) {
        auto& [r, energy, force, cut, slope, rsq] = tables[{i, j}];
        cut = cutoff;
        rsq = true;
        r.resize(nodes);
        energy.resize(nodes);
        force.resize(nodes);
        for (int k = 0; k < nodes; ++k)
        {
            r[k] = std::sqrt(4 + (cutoff * cutoff - 4) * k / (nodes - 1));
            const double u = std::pow(sigma / r[k], 6);
            energy[k] = 4 * epsilon * u * (u - 1);
            force[k] = 24 * epsilon * u * (2 * u - 1) / r[k];
        }
    };
    add(0, 0, liquid::kEps, liquid::kSigma, liquid::kCutoff);
    add(0, 1, 0.009, 3.3, 8.2);
    add(1, 1, 0.008, 3.2, 8.0);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 0.3});
    eval.set_evaluator(cpu::PairTable{tables, nodes, {1, 1, 1}, "spline"});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.artifact("snapshot.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const double energy = frame.meta.get(kEnergy);
    s.metric("atoms", n, "atoms");
    s.metric("potential", energy, "eV");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "eV", "Only pair forces are active");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum / n, 1e-10, "eV/angstrom", "Zero net force per atom");
    }
}
} // namespace
