/// @brief Fixed-composition MC on seven-site cells at liquid density.
// atv_perf run --case sampling.identity-exchange-cpu --threads 1 --repeats 1 --warmup 0
// 48,013 atoms, two warm-up trials then 100 uphill returns. Best of five alternating runs on
// AMD EPYC 9655 with one thread each. Atomiverse 6.1433 s, OpenMM 8.6.1.dev-b399af4 CPU 22.217 s
// using setPositions and getState(energy=True) on both the trial and the restored state.
#include "../core/perf.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <utility>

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
    for (int h = 1; h <= n; h += 7)
    {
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
    cpu::mc::MC chain(1.e-4, 42);
    chain.set_units("real");
    chain.set_mover(cpu::mc::AtomIdentityExchangeMove({{1, 2}}));
    chain.set_neighbor(cpu::NeighborList<>{10, 2.5, 1, 0, true});
    constexpr double kj = 1 / 4.184;
    chain.set_evaluator(cpu::BondHarmonic{{2 * kj}, {3.4}});
    chain.set_evaluator(cpu::AngleHarmonic{{27.5 * kj}, {1.87}});
    chain.set_evaluator(cpu::DihedralCharmm{{2.3 * kj}, {3}, {.37}});
    chain.set_evaluator(cpu::ImproperCvff{{1.7 * kj}, {-1}, {2}});
    cpu::PairLJCut pair({{0, 0, .2 * kj, 2.7}, {1, 1, 1.2 * kj, 2.7}, {2, 2, .55 * kj, 2.7}}, 10);
    pair.set_energy_shift(false);
    chain.set_evaluator(std::move(pair));
    if (s.threads() > 0)
        chain.set_threads(s.threads());
    chain.build();
    chain.run(frame, 2);
    const auto trials = s.steps(100);
    auto run = [&] { chain.run(frame, trials); };
    s.warmup(run);
    const auto before = chain.attempts();
    const auto energy = chain.current_energy();
    s.measure(static_cast<double>(trials), "trial", run);
    s.metric("atoms", n, "count");
    s.metric("potential", chain.current_energy(), "kcal/mol");
    // The initial energy is extensive. Only one pair swaps and its periodic
    // copies are beyond the cutoff for every allowed cell size.
    constexpr double initial = 15507.361851056332;
    constexpr double swapped = 15507.335577227363;
    s.check_oracle("potential", chain.current_energy(), initial * (n / 48013.0) + (swapped - initial), 0, 1e-8,
                   "kcal/mol", "OpenMM 8.6.1.dev-b399af4 Reference, 19^3 cells as above, swap sites 1 and 2");
    s.check_invariant("attempts", chain.attempts() - before - trials * s.repeats(), 0, "count",
                      "One proposal per trial");
    s.check_invariant("retained energy", chain.current_energy() - energy, 1e-8, "kcal/mol",
                      "Uphill swaps freeze out after equilibration");
}
} // namespace
