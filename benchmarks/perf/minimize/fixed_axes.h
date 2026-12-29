#pragma once

#include "../core/perf.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace atv_perf::minimize
{
// atv_perf run --case minimize.optimizers-cpu --variant fixed-axes-sd --size 50000 --threads 1
// AMD EPYC 9655, one thread, load average 119.5. Best of five fresh rings after one warmup,
// 134 steps on 50000 sites. Native 0.185157 s, Python Minimize.run(frame, 1000) 0.311271 s.
// The analytic harmonic minimum below has no reference program or comparison time.
inline void measure_fixed_axes(Session& s)
{
    using namespace ATV;
    const int n = s.size(50000);
    if (n < 8 || n % 8 != 0)
        throw UsageError("The ring needs a positive multiple of eight sites per periodic cell");
    const BigInt budget = s.steps(1000);
    cpu::Frame initial(n);
    initial.box = cpu::Box::cubic(n);
    initial.blocks.emplace("fixed_axes", cpu::Block(n));
    using cpu::minimizer::internal::axis_columns;
    for (const auto& column : axis_columns)
        initial.block("fixed_axes").insert(column.key, {.dtype = column.dtype});
    const auto tag = initial.span(kAtom_tag);
    const auto mass = initial.span(kAtom_mass);
    const auto x = initial.span(kAtom_x);
    const auto y = initial.span(kAtom_y);
    const auto z = initial.span(kAtom_z);
    const auto locked = initial.span(axis_columns[0]);
    const auto lock_z = initial.span(axis_columns[3]);
    for (int i = 0; i < n; ++i)
    {
        locked[i] = i + 1;
        tag[i] = i + 1;
        mass[i] = 1;
        lock_z[i] = 1;
        const double phase = std::numbers::pi * i / 4;
        x[i] = 8 + 0.25 * std::cos(phase);
        y[i] = 8 + 0.25 * std::sin(phase);
        z[i] = i + (i % 2 ? 0.375 : 0.625);
    }
    initial.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
        initial.add_bond(i + 1, (i + 1) % n + 1, 0);
    initial.build_special_list();

    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    if (s.threads() > 0)
        opt.set_threads(s.threads());
    opt.set_optimizer(cpu::minimizer::SteepestDescent{0.25});
    opt.set_evaluator(cpu::BondHarmonic{{0.5}, {0.0}});
    opt.add_criterion(cpu::ForceConverged{1e-10, 1e-10, 1e-10, 1e-10, 1e-12});
    opt.build();
    s.warmup([&] {
        auto f = initial;
        opt.run(f, budget);
    });
    std::vector<cpu::Frame> frames(s.repeats(), initial);
    std::size_t next = 0;
    BigInt moves = 0;
    s.measure(1, "relaxation", [&] {
        moves = opt.run(frames[next++], budget);
        if (!opt.converged())
            throw std::runtime_error("Ring did not converge within the iteration budget");
    });

    // The transverse Fourier mode decays by 1 - (2 - sqrt(2))/4 per step.
    // The alternating z spacings 3/4 and 5/4 fix the remaining energy and forces.
    double error = 0;
    double reaction = 0;
    double energy = 0;
    for (const auto& f : frames)
    {
        const auto px = f.span(kAtom_x);
        const auto py = f.span(kAtom_y);
        const auto pz = f.span(kAtom_z);
        const auto fz = f.span(kAtom_fz);
        energy = std::max(energy, std::abs(f.meta.get(kEnergy) - 17. * n / 32));
        for (int i = 0; i < n; ++i)
        {
            if (pz[i] != i + (i % 2 ? 0.375 : 0.625))
                throw std::runtime_error("A locked z coordinate changed");
            error = std::max({error, std::abs(px[i] - 8.), std::abs(py[i] - 8.)});
            reaction = std::max(reaction, std::abs(fz[i] - (i % 2 ? 0.5 : -0.5)));
        }
    }
    s.metric("atoms", n, "count");
    s.metric("iterations_to_converge", moves, "count");
    s.check_invariant("transverse_error", error, 1e-8, "sigma", "Transverse coordinates approach the preserved mean");
    s.check_invariant("reaction_error", reaction, 1e-8, "epsilon/sigma", "Alternating z forces of magnitude 1/2");
    s.check_invariant("energy_error", energy, 1e-8, "epsilon", "Harmonic ring minimum 17N/32");
}
} // namespace atv_perf::minimize
