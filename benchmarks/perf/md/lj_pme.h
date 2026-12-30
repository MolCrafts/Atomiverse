/// @brief Matched full dispersion steps at reduced density 0.8 on a fixed mesh.
#pragma once
#include "../core/timer.h"
#include <cmath>
#include <random>

// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

ATV_PERF_CASE(s, {lj_pme_backend == Backend::cpu ? "md.lj-pme-cpu" : "md.lj-pme-cuda", lj_pme_backend,
                  Scope::steady_loop, "Binary LJ-PME with energy and virial on a 96^3 mesh",
                  lj_pme_backend == Backend::cpu ? std::vector<std::string>{"arithmetic", "tilted"}
                                                 : std::vector<std::string>{"arithmetic"}})
{
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("LJ-PME needs a side in [8,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(10);
    const double spacing = std::cbrt(1.0 / .8);
    cpu::Frame frame(n);
    const double length = side * spacing;
    frame.box = cpu::Box::cubic(length);
    const bool tilted = s.variant() == "tilted";
    if (tilted)
    {
        auto cell = frame.box.cell();
        cell(0, 1) = .14 * length;
        cell(0, 2) = -.08 * length;
        cell(1, 2) = .06 * length;
        frame.box.set_cell(cell);
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> jitter(-.05, .05);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = i % 2;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = (i % side + .5) * spacing + jitter(rng);
        frame.span(kAtom_y)[i] = (i / side % side + .5) * spacing + jitter(rng);
        frame.span(kAtom_z)[i] = (layer + .5) * spacing + jitter(rng);
        if (tilted)
        {
            const Vec3 r{frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]};
            const auto position = frame.box.to_cartesian(r / length);
            frame.span(kAtom_x)[i] = position[0];
            frame.span(kAtom_y)[i] = position[1];
            frame.span(kAtom_z)[i] = position[2];
        }
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] = frame.span(kAtom_vz)[i] = 0;
    }
    backend::md::MD md;
    md.set_units("lj");
    md.set_neighbor(LJList{4., .3});
    md.set_evaluator(backend::PairLJPME{
        {{0, 0, .7, 1.1}, {1, 1, 1.3, .95}}, 4., .67, {96, 96, 96}, 5, longrange::LJMix::arithmetic});
    md.set_integrator(backend::md::VelocityVerlet{1e-5});
    md.set_thermo(1, {"pe", "press"});
    md.build();
    md.run(frame, 0);
    Timer timer(s, md, frame, steps);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    double residual = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        double momentum = 0;
        const auto v = frame.span(key);
        for (int i = 0; i < n; ++i)
            momentum += v[i];
        residual += momentum * momentum;
    }
    s.check_invariant("momentum", std::sqrt(residual) / n, 1e-10, "lj/atom",
                      "Unit masses, zero initial momentum and internal forces only");
}
} // namespace atv_perf
