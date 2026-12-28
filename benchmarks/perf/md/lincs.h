/// @brief Matched CPU and CUDA LINCS runs on LJ trimers.
#pragma once
// Included once per backend. ATV_PERF_CASE gives its functions internal linkage.
namespace atv_perf
{
using namespace ATV;

ATV_PERF_CASE(s, {lincs_backend == Backend::cpu ? "md.lincs-cpu" : "md.lincs-cuda",
                  lincs_backend,
                  Scope::steady_loop,
                  "Velocity Verlet with LINCS on LJ trimers",
                  {"lj"}})
{
    const int side = s.size(36);
    if (side < 9 || side % 3 || side > 1290)
        throw UsageError("LINCS requires a multiple of three in [9,1290]");
    const int n = side * side * side;
    const double spacing = std::cbrt(1. / .8);
    constexpr double bend = .25;
    constexpr double dt = .001;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / side / side;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = (.5 + i % side) * spacing;
        f.span(kAtom_y)[i] = (.5 + i / side % side) * spacing + (i % 3 == 1 ? bend : 0.);
        f.span(kAtom_z)[i] = (.5 + layer) * spacing;
        f.span(kAtom_vx)[i] = 0;
        f.span(kAtom_vy)[i] = 0;
        f.span(kAtom_vz)[i] = .5 * (i % 3 - 1);
    }
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 3)
    {
        f.add_bond(i, i + 1, 0);
        f.add_bond(i + 1, i + 2, 0);
    }
    f.build_special_list();
    backend::md::FixLincs fix(dt, 1e-12);
    fix.constrain_bond(0, std::hypot(spacing, bend));
    backend::md::MD md;
    md.set_units("lj");
    md.set_neighbor(LincsList{2.5, .3});
    auto scaled = backend::PairLJCut{1, 1, 2.5};
    scaled.set_special_bonds(0, 1, 1);
    md.set_evaluator(std::move(scaled));
    md.set_integrator(backend::md::VelocityVerlet{dt});
    md.set_observer(std::move(fix));
    s.instrument(md);
    md.build();
    md.run(f, 0);
    const BigInt steps = s.steps(100);
    auto advance = [&] {
        if (md.run(f, steps) != steps)
            throw std::runtime_error("LINCS run stopped early");
    };
    s.warmup(advance);
    s.measure(steps, "step", advance);
    s.attach(md);
    s.metric("atoms", n, "count");
    s.metric("potential", f.meta.get(kEnergy), "lj");
}
} // namespace atv_perf
