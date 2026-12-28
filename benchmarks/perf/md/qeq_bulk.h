/// @brief Matched binary liquid-density lattice with a small distortion.
#pragma once
#include <cmath>

// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

ATV_PERF_CASE(s, {qeq_backend == Backend::cpu ? "md.qeq-bulk-cpu" : "md.qeq-bulk-cuda",
                  qeq_backend,
                  Scope::steady_loop,
                  "Point QEq and shifted Coulomb at reduced density 0.8",
                  {"fixed"}})
{
    const int side = s.size(36);
    if (side < 8 || side % 2 || side > 1290)
        throw UsageError("QEq requires an even side in [8,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(10);
    const double spacing = std::cbrt(1. / 0.8);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / side / side;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1 + (x + y + z) % 2;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_x)[i] = 0.5 + x * spacing + 0.04 * std::sin(i);
        f.span(kAtom_y)[i] = 0.5 + y * spacing;
        f.span(kAtom_z)[i] = 0.5 + z * spacing;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    backend::md::QEq qeq(2.5);
    qeq.set_type(1, -2, 40);
    qeq.set_type(2, 2, 40);
    backend::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(QEqList{2.5, 0.3});
    sim.set_integrator(backend::md::VelocityVerlet{0.001});
    sim.set_evaluator(backend::PairCoulSoft{2.5, 1});
    sim.on(md::Phase::pre_force).add_ref(qeq, -50);
    s.instrument(sim);
    sim.build();
    sim.run(f, 0);
    auto advance = [&] { sim.run(f, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(sim);
    s.check_invariant("neutrality", qeq.net_charge(), 1e-12, "lj", "Constrained total charge");
    s.metric("objective", qeq.qeq_energy(), "lj");
    s.metric("pair", f.meta.get(kEnergy), "lj");
    s.metric("atoms", n, "atoms");
}
} // namespace atv_perf
