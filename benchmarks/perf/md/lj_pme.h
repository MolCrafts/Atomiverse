/// @brief Matched full dispersion steps at reduced density 0.8 on a fixed mesh.
#pragma once
#include <cmath>
#include <random>

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {lj_pme_backend == Backend::cpu ? "md.lj-pme-cpu"
                                                 : "md.lj-pme-cuda",
                  lj_pme_backend,
                  Scope::steady_loop,
                  "Binary LJ-PME with energy and virial on a 96^3 mesh",
                  {"arithmetic"}}) {
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("LJ-PME needs a side in [8,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(10);
    const double spacing = std::cbrt(1.0 / .8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jitter(-.05, .05);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = i % 2;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = (i % side + .5) * spacing + jitter(rng);
        frame.span(kAtom_y)[i] = (i / side % side + .5) * spacing + jitter(rng);
        frame.span(kAtom_z)[i] = (i / side / side + .5) * spacing + jitter(rng);
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] =
            frame.span(kAtom_vz)[i] = 0;
    }
    backend::md::MD md;
    md.set_units("lj");
    md.set_neighbor(LJList{4., .3});
    md.set_evaluator(backend::PairLJPME{{{0, 0, .7, 1.1}, {1, 1, 1.3, .95}},
                                        4.,
                                        .67,
                                        {96, 96, 96},
                                        5,
                                        longrange::LJMix::arithmetic});
    md.set_integrator(backend::md::VelocityVerlet{1e-5});
    md.set_thermo(1, {"pe", "press"});
    s.instrument(md);
    md.build();
    md.run(frame, 0);
    auto advance = [&] { md.run(frame, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(md);
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    double residual = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
        double momentum = 0;
        const auto v = frame.span(key);
        for (int i = 0; i < n; ++i)
            momentum += v[i];
        residual += momentum * momentum;
    }
    s.check_invariant(
        "momentum", std::sqrt(residual) / n, 1e-10, "lj/atom",
        "Unit masses, zero initial momentum and internal forces only");
}
} // namespace
