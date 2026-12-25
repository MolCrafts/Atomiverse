/// @brief Matched Gear steps on a periodic two-species Born lattice.
#pragma once
#include <cmath>

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {gear_backend == Backend::cpu ? "md.gear-cpu" : "md.gear-cuda",
                  gear_backend,
                  Scope::steady_loop,
                  "Gear PC on a Born lattice",
                  {"plain", "kinetic", "flow", "transverse", "config"}}) {
    const int side = s.size(32);
    if (side < 8 || side % 2 || side > 1290)
        throw UsageError("Gear needs an even side in [8,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(100);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(1.2 * side);
    for (int i = 0; i < n; ++i) {
        int x = i % side, y = i / side % side, z = i / side / side;
        int type = (x + y + z) % 2;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = type;
        frame.span(kAtom_mass)[i] = 1 + type;
        frame.span(kAtom_x)[i] = .5 + 1.2 * x + .02 * type;
        frame.span(kAtom_y)[i] = .5 + 1.2 * y;
        frame.span(kAtom_z)[i] = .5 + 1.2 * z;
        frame.span(kAtom_vx)[i] = .1 * (2 * (x % 2) - 1);
        frame.span(kAtom_vy)[i] = .2 * (2 * (z % 2) - 1);
        frame.span(kAtom_vz)[i] = .15 * (2 * (y % 2) - 1);
    }
    backend::md::MD md;
    md.set_units("lj");
    md.set_neighbor(GearList{3, .3});
    md.set_evaluator(backend::PairBorn{{{0, 0, 2, .35, 1, .12, .01},
                                        {0, 1, 2.2, .34, 1, .15, .012},
                                        {1, 1, 1.8, .36, 1, .1, .009}},
                                       3}
                         .set_energy_shift(true));
    using backend::md::GearPC;
    using cpu::md::GaussKind;
    constexpr double dt = 1e-4;
    auto kind = s.variant();
    if (kind == "plain")
        md.set_integrator(GearPC{dt});
    else if (kind == "config")
        md.set_integrator(
            GearPC{dt, cpu::md::ConfigurationalThermostat{.04, 5. * n}});
    else {
        GaussKind g;
        if (kind == "flow")
            g = GaussKind::Flow;
        else if (kind == "transverse")
            g = GaussKind::Transverse;
        else if (kind == "kinetic")
            g = GaussKind::Kinetic;
        else
            throw UsageError("unknown Gear thermostat");
        md.set_integrator(GearPC{dt, cpu::md::GaussThermostat{g, .04, 0}});
    }
    s.instrument(md);
    md.build();
    md.run(frame, 0);
    auto advance = [&] { md.run(frame, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(md);
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    // Pair forces and thermostat projection conserve total momentum.
    double residual = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
        double p = 0;
        for (int i = 0; i < n; ++i)
            p += frame.span(kAtom_mass)[i] * frame.span(key)[i];
        residual += p * p;
    }
    s.check_invariant("momentum", std::sqrt(residual) / n, 1e-10, "lj/atom",
                      "Zero initial momentum and internal forces only");
}
} // namespace
