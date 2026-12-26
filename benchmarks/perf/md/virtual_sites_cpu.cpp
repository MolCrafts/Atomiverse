/// @brief Alternating weighted and out-of-plane LJ centers at liquid density.
#include "../harness/perf.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/dynamics/virtual_sites.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>

namespace {
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"md.virtual-sites-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "LJ centers on three moving parents",
                  {"both"}}) {
    const int side = s.size(23);
    if (side < 8 || side > 812)
        throw UsageError("virtual sites need a side in [8,812]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1 / .8);
    cpu::Frame f(4 * n);
    f.box = cpu::Box::cubic(side * spacing);
    cpu::md::VirtualSites sites;
    for (int m = 0; m < n; ++m) {
        const int p = 4 * m;
        for (int j = 0; j < 4; ++j) {
            int i = p + j;
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_mass)[i] = j == 3 ? 0 : 1;
            f.span(kAtom_type)[i] = j == 3 ? 1 : 0;
            f.span(kAtom_x)[i] = (.25 + m % side) * spacing + (j == 1 ? .3 : 0);
            f.span(kAtom_y)[i] =
                (.25 + m / side % side) * spacing + (j == 2 ? .3 : 0);
            f.span(kAtom_z)[i] = (.25 + m / side / side) * spacing;
            f.span(kAtom_vx)[i] = j == 3 ? 0 : .05 * std::sin(m);
            f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
        }
        if (m % 2)
            sites.add_weighted3(p + 3, p, p + 1, p + 2, .4);
        else
            sites.add_out_of_plane3(p + 3, p, p + 1, p + 2, .21, .32, .46);
    }
    cpu::md::VirtualSites::Place place(sites);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{.0001});
    sim.set_evaluator(cpu::PairLJCut{{{1, 1, 1, 1}}, 2.5});
    sim.set_neighbor(cpu::md::NeighborList<>{2.5, .3, 10, 0, false});
    sim.on(md::Phase::post_integrate).add_ref(place, 100);
    sim.on(md::Phase::pre_force).add_ref(place, 50);
    sim.on(md::Phase::post_force)
        .add(cpu::md::VirtualSites::Redistribute(sites), 50);
    s.instrument(sim);
    sim.build();
    sim.run(f, 0);
    const BigInt steps = s.steps(20);
    auto advance = [&] { sim.run(f, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(sim);
    s.metric("atoms", 4 * n, "count");
    s.metric("sites", n, "count");
    s.metric("potential", f.meta.get(kEnergy), "lj");
    s.check_invariant("finite", std::isfinite(f.meta.get(kEnergy)) ? 0 : 1, 0,
                      "flag", "Finite potential after redistribution");
}
} // namespace
