/// @brief Matched Gear steps on a periodic two-species Born lattice.
#pragma once
#include <array>
#include <cmath>
#include <optional>
#include <string_view>

// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

inline cpu::md::GaussKind gauss_kind(std::string_view name)
{
    if (name == "flow")
        return cpu::md::GaussKind::Flow;
    if (name == "transverse")
        return cpu::md::GaussKind::Transverse;
    if (name == "kinetic")
        return cpu::md::GaussKind::Kinetic;
    throw UsageError("unknown Gear thermostat");
}

ATV_PERF_CASE(s, {gear_backend == Backend::cpu ? "md.gear-cpu" : "md.gear-cuda",
                  gear_backend,
                  Scope::steady_loop,
                  "Gear PC on a Born lattice",
                  {"plain", "kinetic", "flow", "transverse", "config"}})
{
    const int side = s.size(32);
    if (side < 8 || side % 2 || side > 1290)
        throw UsageError("Gear needs an even side in [8,1290]");
    const int n = side * side * side;
    const BigInt steps = s.steps(100);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(1.2 * side);
    for (int i = 0; i < n; ++i)
    {
        int x = i % side;
        int y = i / side % side;
        int z = i / side / side;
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
    using backend::md::GearPC;
    constexpr double dt = 1e-4;
    constexpr double target = .04;
    const auto kind = s.variant();
    std::optional<GearPC> gear;
    if (kind == "plain")
    {
        gear.emplace(dt);
    }
    else if (kind == "config")
    {
        gear.emplace(dt, cpu::md::ConfigurationalThermostat{target, 5. * n});
    }
    else
    {
        gear.emplace(dt, cpu::md::GaussThermostat{gauss_kind(kind), target, 0});
    }
    backend::md::MD md;
    md.set_units("lj");
    md.set_neighbor(GearList{3, .3});
    auto shifted = backend::PairBorn{
        {{0, 0, 2, .35, 1, .12, .01}, {0, 1, 2.2, .34, 1, .15, .012}, {1, 1, 1.8, .36, 1, .1, .009}}, 3};
    shifted.set_energy_shift(true);
    md.set_evaluator(std::move(shifted));
    md.set_integrator_ref(*gear);
    s.instrument(md);
    md.build();
    md.run(frame, 0);
    auto advance = [&] { md.run(frame, steps); };
    s.warmup(advance);
    const double xi = gear->xi();
    s.measure(steps, "step", advance);
    s.attach(md);
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    // Pair forces and thermostat projection conserve total momentum.
    double residual = 0;
    double twice_k = 0;
    long long dof = 0;
    const auto mass = frame.span(kAtom_mass);
    const auto type = frame.span(kAtom_type);
    const std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto v = frame.span(velocity[axis]);
        // Flow removes each species' x drift. Transverse leaves x free.
        const int groups = axis == 0 && kind == "flow" ? 2 : 1;
        const bool free_axis = axis == 0 && kind == "transverse";
        double p[2]{};
        double m[2]{};
        double mv2 = 0;
        for (int i = 0; i < n; ++i)
        {
            const int g = groups == 2 ? type[i] : 0;
            m[g] += mass[i];
            p[g] += mass[i] * v[i];
            mv2 += mass[i] * v[i] * v[i];
        }
        residual += (p[0] + p[1]) * (p[0] + p[1]);
        if (!free_axis)
        {
            for (int g = 0; g < groups; ++g)
                mv2 -= p[g] * p[g] / m[g];
            twice_k += mv2;
            dof += n - groups;
        }
    }
    s.check_invariant("momentum", std::sqrt(residual) / n, 1e-10, "lj/atom",
                      "Zero initial momentum and internal forces only");
    if (kind == "config")
    {
        const double change = gear->xi() - xi;
        s.check_invariant("feedback", std::isfinite(change) && change != 0 ? 0 : 1, 0, "flag",
                          "Configurational feedback must evolve");
    }
    else if (kind != "plain")
    {
        s.check_invariant("temperature", twice_k / (dof * target) - 1, 1e-9, "fraction",
                          "Constrained kinetic temperature equals the Gaussian target");
    }
}
} // namespace atv_perf
