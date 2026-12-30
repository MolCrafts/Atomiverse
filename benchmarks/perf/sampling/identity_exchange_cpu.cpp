/// @brief Fixed-composition MC on seven-site cells at liquid density.
// atv_perf run --case sampling.identity-exchange-cpu --threads 1 --repeats 1 --warmup 0
// 48,013 atoms, 6.75 Å cutoff, 2.5 Å skin, two warm-up trials then 100 distinct terminal pairs.
// Best of five alternating runs on AMD EPYC 9655, one thread each, OpenMM 8.6.1.dev-b399af4 CPU
// scoring both trial and restored coordinates with setPositions and getState(energy=True).
// Native 3.23247 s versus 14.4544 s. Python MC.run 5.35540 s versus 14.5229 s.
#include "../core/perf.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.identity-exchange-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Terminal exchange with angles, proper and ordered improper torsions and typed LJ",
                  {"liquid"}})
{
    const int side = s.size(19);
    if (side < 4 || side > 674)
        throw UsageError("Use 4 to 674 cells per side");
    const int n = 7 * side * side * side;
    constexpr double spacing = 3.4;
    constexpr double basis[7][3] = {{.06, 0, 0}, {1, 1, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}, {1, 1, 1}, {0, 1, 0}};
    constexpr double mass[7] = {1.008, 18.998, 12.011, 12.011, 15.999, 14.007, 39.948};
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(2 * side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int cell = i / 7;
        const int layer = cell / side / side;
        const int atom = i % 7;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = atom < 2 ? atom : 2;
        frame.span(kAtom_mass)[i] = mass[atom];
        frame.span(kAtom_x)[i] = (2 * layer + basis[atom][0] + .25) * spacing;
        frame.span(kAtom_y)[i] = (2 * (cell / side % side) + basis[atom][1] + .25) * spacing;
        frame.span(kAtom_z)[i] = (2 * (cell % side) + basis[atom][2] + .25) * spacing;
    }
    frame.rebuild_tag_index(0, n);
    std::vector<std::array<TagInt, 2>> pairs;
    for (int h = 1; h <= n; h += 7)
    {
        // Separate candidate cells by two periods in x and y. In z one period
        // already exceeds the cutoff. Start each pair in its lower-energy order.
        const int x = (h - 1) / 7 / side / side;
        const int y = (h - 1) / 7 / side % side;
        if (x % 2 == 0 && y % 2 == 0 && x < side - 1 && y < side - 1)
        {
            pairs.push_back({h, h + 1});
            std::swap(frame.span(kAtom_x)[h - 1], frame.span(kAtom_x)[h]);
            std::swap(frame.span(kAtom_y)[h - 1], frame.span(kAtom_y)[h]);
        }
        frame.add_bond(h, h + 2, 0);
        frame.add_bond(h + 2, h + 1, 0);
        frame.add_bond(h + 2, h + 3, 0);
        frame.add_bond(h + 3, h + 4, 0);
        frame.add_bond(h + 2, h + 5, 0);
        for (int t : {h, h + 1})
        {
            frame.add_angle(t, h + 2, h + 3, 0);
            frame.add_dihedral(t, h + 2, h + 3, h + 4, 0);
            frame.add_improper(t, h + 2, h + 3, h + 5, 0);
        }
        frame.add_angle(h, h + 2, h + 1, 0);
    }
    constexpr double sigma = 2.7;
    constexpr double cutoff = 2.5 * sigma;
    constexpr double kj = 1 / 4.184;
    const auto trials = s.steps(100);
    std::optional<cpu::mc::MC> chain;
    double energy = 0;
    const auto reset = [&] {
        // Restart the shared proposal and Metropolis stream for every sample.
        // Seed 44 draws 102 different pairs from the 1,539 candidates at side 19.
        auto& mc = chain.emplace(1.e-4, 44);
        mc.set_units("real");
        mc.set_mover(cpu::mc::AtomIdentityExchangeMove(pairs));
        mc.set_neighbor(cpu::NeighborList<>{cutoff, 2.5});
        mc.set_evaluator(cpu::BondHarmonic{{2 * kj}, {spacing}});
        mc.set_evaluator(cpu::AngleHarmonic{{27.5 * kj}, {1.87}});
        mc.set_evaluator(cpu::DihedralCharmm{{2.3 * kj}, {3}, {.37}});
        mc.set_evaluator(cpu::ImproperCvff{{1.7 * kj}, {-1}, {2}});
        cpu::PairLJCut pair({{0, 0, .2 * kj, sigma}, {1, 1, 1.2 * kj, sigma}, {2, 2, .55 * kj, sigma}}, cutoff);
        pair.set_energy_shift(false);
        mc.set_evaluator(std::move(pair));
        if (s.threads() > 0)
            mc.set_threads(s.threads());
        mc.build();
        mc.run(frame, 2);
        energy = mc.current_energy();
    };
    const auto run = [&] { chain->run(frame, trials); };
    s.warmup([&] {
        reset();
        run();
    });
    s.measure({.units = static_cast<double>(trials),
               .unit = "trial",
               .run = run,
               .reset = reset,
               .subtract = {},
               .recorded = {}});
    if (!chain)
        throw UsageError("Identity exchange requires at least one sample");
    s.metric("atoms", n, "count");
    s.metric("potential", chain->current_energy(), "kcal/mol");
    // Candidate terminals cannot interact with one another across cells.
    // Scale the periodic background by volume and the energy change by pair count.
    constexpr double base = 16741.197472751097;
    constexpr double prepared = 16688.790415393087;
    const double expected = base * (n / 48013.0) + (prepared - base) * (pairs.size() / 1539.0);
    s.check_oracle("potential", chain->current_energy(), expected, 0, 1e-8, "kcal/mol",
                   "OpenMM 8.6.1.dev-b399af4 Reference, 19^3 cells before and after preparing the 1539 pairs");
    s.check_invariant("attempts", chain->attempts() - 2 - trials, 0, "count", "One proposal per trial");
    s.check_invariant("accepts", chain->accepts(), 0, "count", "All exchanges are uphill at 0.0001 K");
    s.check_invariant("retained energy", chain->current_energy() - energy, 1e-8, "kcal/mol",
                      "Rejection restores the initial energy");
}
} // namespace
