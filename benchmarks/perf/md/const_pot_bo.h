#pragma once
// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;
ATV_PERF_CASE(s, {plate_backend == Backend::cpu ? "md.const-pot-bo-cpu" : "md.const-pot-bo-cuda",
                  plate_backend,
                  Scope::steady_loop,
                  "Constrained Gaussian electrodes in a dense electrolyte",
                  {"plates", "moving"}})
{
    constexpr int side = 24;
    constexpr int layers = 87;
    constexpr int plate = side * side;
    constexpr int n = plate * layers;
    constexpr double spacing = 3.2;
    constexpr double cutoff = 10;
    constexpr double skin = 1;
    const BigInt steps = s.steps(3);
    const bool moving = s.variant() == "moving";
    cpu::Frame f(n);
    f.box = cpu::Box::orthorhombic(side * spacing, side * spacing, (layers + 4) * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / plate;
        const int type = z == 0 ? 1 : (z == layers - 1 ? 2 : 3);
        const int sign = (x + y + z) % 2 ? 1 : -1;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = type;
        f.span(kAtom_mass)[i] = type == 3 ? 35 : 197;
        f.span(kAtom_charge)[i] = type == 3 ? sign : 0;
        f.span(kAtom_x)[i] = (x + 0.5) * spacing;
        f.span(kAtom_y)[i] = (y + 0.5) * spacing;
        f.span(kAtom_z)[i] = (z + 2.5) * spacing;
        f.span(kAtom_vx)[i] = type == 3 ? sign : (moving ? (type == 1 ? .5 : -.5) : 0);
        f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    backend::md::ConstPotBO bo(1.4);
    bo.set_rebuild_matrix_every_step(moving);
    bo.add_electrode(1, 0.5, 0.8);
    bo.add_electrode(2, -0.5);
    backend::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(PlateList{cutoff, skin});
    sim.set_integrator(backend::md::VelocityVerlet{0.0005});
    sim.on(md::Phase::pre_force).add_ref(bo, -50);
    sim.set_evaluator(backend::PairGaussianCoul{cutoff, {0, 0.8, 1.4, 0}});
    sim.set_evaluator(backend::electrodes::ChargingWork{{1, 2}, {0.5, -0.5}});
    if (!moving)
    {
        sim.set_observer(backend::md::FixFreeze{1});
        sim.set_observer(backend::md::FixFreeze{2});
    }
    s.instrument(sim);
    const auto start = std::chrono::steady_clock::now();
    sim.build();
    sim.run(f, 0);
    s.metric("setup", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), "s");
    auto advance = [&] { sim.run(f, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(sim);
    s.metric("electrodes", 2 * plate, "atoms");
    s.metric("electrolyte", n - 2 * plate, "atoms");
    s.metric("image_range", bo.xy_image_range(), "cells");
    s.metric("cutoff", cutoff, "angstrom");
    s.metric("skin", skin, "angstrom");
    s.check_invariant("neutrality", bo.neutrality_residual(), 1e-12, "e", "Projected plate charge");
}
} // namespace atv_perf
