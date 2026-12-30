// atv_perf run --case md.three-body-table-cpu --threads 1 --artifacts snapshots
// Seed 20261029, 37³ atoms, 100 untimed 5 fs steps, types by tag parity.
// AMD EPYC 9655, 50,653 atoms, one thread, best of five alternating calls.
// Native 0.136388 s, Python Evaluate.run 0.144989 s, LAMMPS 22 Jul 2025 Update 4
// threebody/table linear 16, neighbor 0.3 bin, run 0 pre yes post no 0.332138 s.
#include <string>
#include <utility>

#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/three_body_table.h"
#include "lj_liquid.h"
#include "snapshot.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s,
    {"md.three-body-table-cpu", Backend::cpu, Scope::warm_e2e, "Binary liquid with tabulated triplets", {"periodic"}})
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

    constexpr int nodes = 16;
    cpu::ThreeBodyTable::Tables tables;
    for (const std::string i : {"A", "B"})
    {
        for (const std::string j : {"A", "B"})
        {
            for (const std::string k : {"A", "B"})
            {
                auto& grid = tables[{i, j, k}];
                grid = {5.5, nodes, 2.5, 5.5, {}};
                auto& rows = std::get<4>(grid);
                const int count = static_cast<int>(i == "B") + static_cast<int>(j == "B") + static_cast<int>(k == "B");
                const double scale = 1e-5 * (1 + count);
                for (int p = 0; p < nodes; ++p)
                {
                    for (int q = j == k ? p : 0; q < nodes; ++q)
                    {
                        for (int h = 0; h < 2 * nodes; ++h)
                        {
                            const double u = scale * (nodes - p);
                            const double v = scale * (nodes - q);
                            const double w = scale * (h + 1);
                            rows.push_back({u, v, -u, w, -v, -w, u + v + w});
                        }
                    }
                }
            }
        }
    }
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{5.5, 0.3});
    eval.set_evaluator(cpu::ThreeBodyTable{{{0, "A"}, {1, "B"}}, std::move(tables)});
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
