/// @brief Binary label flips at reduced density 0.8 with periodic LJ interactions.
/// atv_perf run --case sampling.semigrand-transmutation-cpu --size 37 --steps 100 --threads 1
/// AMD EPYC 9655, 50,653 sites, one warm-up then best of five on one thread:
/// 2.881 s per 100 trials, 2.900 s via Python MC.run. Analytic reference has no runtime.
#include "../core/timer.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/transmutation_move.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"sampling.semigrand-transmutation-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Binary semigrand LJ at reduced density 0.8",
                  {"fixed"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("Semigrand sampling requires a side in [6,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(100);
    const double spacing = std::cbrt(1. / 0.8);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = 0.5 + (i % side) * spacing + 0.04 * std::sin(i);
        f.span(kAtom_y)[i] = 0.5 + (i / side % side) * spacing;
        const int layer = i / side / side;
        f.span(kAtom_z)[i] = 0.5 + layer * spacing;
    }
    cpu::mc::MC sim(7);
    sim.set_units("lj");
    sim.set_semigrand(1., 0.25);
    sim.set_mover(cpu::mc::TransmutationMove{0, 1});
    sim.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    sim.set_evaluator(cpu::PairLJCut{{{0, 0, 1., 1.}, {0, 1, 0.95, 1.}, {1, 1, 0.9, 1.}}, 2.5});
    sim.build();
    sim.run(f, 0);
    Timer timer(s, sim, f, steps);
    timer.warmup();
    const auto before = sim.attempts();
    timer.measure();
    const auto* types = f.span(kAtom_type).data();
    const auto count = std::count(types, types + n, 1);
    using Verb = cpu::mc::Transaction::Verb;
    if (f.nlocal() != n || sim.attempts() - before != s.repeats() * steps || !std::isfinite(sim.current_energy()) ||
        count != n / 2 + sim.accepts(Verb::AtoB) - sim.accepts(Verb::BtoA))
        throw std::runtime_error("Invalid semigrand population, trial count or energy");
    s.metric("atoms", n, "atoms");
    s.metric("fraction_b", static_cast<double>(count) / n, "1");
    s.metric("energy", sim.current_energy(), "lj");
}
} // namespace
