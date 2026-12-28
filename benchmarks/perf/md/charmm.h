/// @brief Four-site zigzag chains at reduced number density 0.8.
#pragma once
#include "snapshot.h"
#include <chrono>
#include <cmath>

// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

ATV_PERF_CASE(s, {chain_backend == Backend::cpu ? "md.charmm-cpu" : "md.charmm-cuda",
                  chain_backend,
                  Scope::steady_loop,
                  "Weighted CHARMM 1-4 in a liquid of four-site chains",
                  {"liquid"}})
{
    const int side = s.size(36);
    if (side < 8 || side % 4 || side > 1288)
        throw UsageError("CHARMM needs a multiple of four in [8,1288]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1. / .8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = i % 2 ? .25 : -.25;
        frame.span(kAtom_x)[i] = .25 + (i % side) * spacing;
        frame.span(kAtom_y)[i] = .25 + (i / side % side) * spacing + .12 * (i % 2);
        frame.span(kAtom_z)[i] = .25 + layer * spacing + .08 * static_cast<double>(i % 4 == 3);
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 4)
    {
        for (int j = i; j < i + 3; ++j)
            frame.add_bond(j, j + 1, 0);
        frame.add_dihedral(i, i + 1, i + 2, i + 3, 0);
    }
    frame.build_special_list();
    backend::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(ChainList{3, .3});
    sim.set_integrator(backend::md::VelocityVerlet{1e-5});
    sim.set_evaluator(backend::BondHarmonic{{30}, {spacing}});
    auto scaled = backend::PairLJCut(1, 1, 3);
    scaled.set_energy_shift(false);
    scaled.set_special_bonds(0, 0, 0);
    sim.set_evaluator(std::move(scaled));
    auto scaled2 = backend::PairCoulCut(3);
    scaled2.set_special_bonds(0, 0, 0);
    sim.set_evaluator(std::move(scaled2));
    sim.set_evaluator(backend::DihedralCharmm({.1}, {3}, {.2}, {1}, {{0, 0, .5, 1}}));
#ifndef __CUDACC__
    if (s.threads() > 0)
        sim.set_threads(s.threads());
#endif
    // Match the LAMMPS deck even when MD gates virials on demand.
    sim.set_thermo(1, {"pe", "press"});
    s.instrument(sim);
    const auto start = std::chrono::steady_clock::now();
    sim.build();
    sim.run(frame, 0);
    const std::chrono::duration<double> setup = std::chrono::steady_clock::now() - start;
    s.metric("setup", setup.count(), "s");
    s.artifact("initial.rank0.csv", [&](std::ostream& out) { write_snapshot(out, frame); });
    const auto steps = s.steps(100);
    auto advance = [&] { sim.run(frame, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(sim);
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
}
} // namespace atv_perf
