/// @brief Matched radial MD cases. The including case selects the backend.
#pragma once

#include <cmath>
#include <optional>
#include <utility>

// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

inline const std::vector<std::string> radial_styles{"wca",       "yukawa",       "buck",       "morse",
                                                    "fene-wca",  "dsf",          "wolf",       "lj-soft",
                                                    "coul-soft", "lj-unshifted", "lj-shifted", "dpd"};

ATV_PERF_CASE(s, {radial_backend == Backend::cpu ? "md.radial-cpu" : "md.radial-cuda", radial_backend,
                  Scope::steady_loop, "Radial pair styles on a distorted lattice", radial_styles})
{
    const int side = s.size(32);
    const BigInt steps = s.steps(100);
    if (side < 8 || side % 2 || side > 1290)
    {
        throw UsageError("radial MD needs an even side in [8,1290] for "
                         "periodic dimers and 32-bit atom counts");
    }
    const int n = side * side * side;
    const double spacing = std::cbrt(1.0 / 0.8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = 0.75;
        frame.span(kAtom_x)[i] = 0.25 + (i % side) * spacing + 0.01 * (i % 2);
        frame.span(kAtom_y)[i] = 0.25 + (i / side % side) * spacing;
        frame.span(kAtom_z)[i] = 0.25 + layer * spacing;
        frame.span(kAtom_vx)[i] = frame.span(kAtom_vy)[i] = frame.span(kAtom_vz)[i] = 0;
    }

    std::optional<backend::PairDpd> dpd;
    backend::md::MD md;
    md.set_units("lj");
    md.set_integrator(backend::md::VelocityVerlet{1e-5});
    auto install = [&](auto pair) {
        if constexpr (requires { pair.set_lambda(0.5); })
            pair.set_lambda(0.5);
        md.set_neighbor(RadialList{pair.pair_cutoff(), 0.3});
        md.set_evaluator(std::move(pair));
    };
    const auto style = s.variant();
    if (style == "wca" || style == "fene-wca")
    {
        install(backend::PairWCA{1, 1});
    }
    else if (style == "yukawa")
    {
        install(backend::PairYukawa{2, 0.8, 3});
    }
    else if (style == "buck")
    {
        install(backend::PairBuck{100, 0.25, 1, 3});
    }
    else if (style == "morse")
    {
        install(backend::PairMorse{1.5, 2, 1.1, 3});
    }
    else if (style == "lj-unshifted" || style == "lj-shifted")
    {
        auto shifted2 = backend::PairLJCut{1, 1, 2.5};
        shifted2.set_energy_shift(style == "lj-shifted");
        install(std::move(shifted2));
    }
    else if (style == "lj-soft")
    {
        install(backend::PairLJSoft{1, 1, 3});
    }
    else if (style == "coul-soft")
    {
        install(backend::PairCoulSoft{3, 1});
    }
    else if (style == "dsf")
    {
        install(backend::PairCoulDSF{0.32, 3});
    }
    else if (style == "wolf")
    {
        install(backend::PairCoulWolf{0.32, 3});
    }
    else if (style == "dpd")
    {
        dpd.emplace(25, 4.5, 1, 2.5, 1e-5, 37291);
        md.set_neighbor(RadialList{dpd->pair_cutoff(), 0.3});
        md.set_evaluator_ref(*dpd);
    }
    else
    {
        throw UsageError("unknown radial pair style");
    }
    if (style == "fene-wca")
    {
        frame.rebuild_tag_index(0, n);
        for (int i = 0; i < n; i += 2)
            frame.add_bond(i, i + 1, 0);
        md.set_evaluator(backend::BondFene{{30.}, {1.5}});
    }
    s.instrument(md);
    md.build();
    md.run(frame, 0);
    const double initial = frame.meta.get(kEnergy);
    auto advance = [&] { md.run(frame, steps); };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(md);
    double kinetic = 0;
    double momentum2 = 0;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        double momentum = 0;
        for (int i = 0; i < n; ++i)
        {
            const double v = frame.span(key)[i];
            kinetic += 0.5 * v * v;
            momentum += v;
        }
        momentum2 += momentum * momentum;
    }
    const double potential = frame.meta.get(kEnergy);
    s.metric("potential", potential, "lj");
    if (dpd)
    {
        s.metric("temperature", (2 * kinetic - momentum2 / n) / (3.0 * (n - 1)), "lj");
        s.metric("momentum", std::sqrt(momentum2), "lj");
#ifdef __CUDACC__
        const int tiles = dpd->packed_tiles();
        s.metric("packed_tiles", tiles, "count");
        s.metric("tiles_per_atom", static_cast<double>(tiles) / n, "count/atom");
#endif
        return;
    }
    s.check_invariant("nve_drift", (potential + kinetic - initial) / n, 1e-6, "lj/atom",
                      "Velocity Verlet at dt=1e-5 with unit masses and zero "
                      "initial velocity");
}
} // namespace atv_perf
