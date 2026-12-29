#include "../core/perf.h"
#include "atomiverse/cpu/path/rest2.h"
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case sampling.rest2-cpu --variant attempt --threads 1
// AMD EPYC 9655, 49,152 atoms (16,384 trimers), 9 Å cutoff, one thread per program.
// Best of five alternating calls after warmup against OpenMM 8.6.1.dev-b399af4 CPU custom forces.
// Python evaluate(x, .25) took 43.234 vs 287.955 ms and attempt(x, y, 1, .25, 0) took 92.632 vs 1078.058 ms.
ATV_PERF_CASE(
    s,
    {"sampling.rest2-cpu", Backend::cpu, Scope::warm_e2e, "Typed REST2 on periodic trimers", {"attempt", "evaluate"}})
{
    const int side = s.size(32);
    if (side < 10 || side > 1024 || side % 2 != 0)
        throw UsageError("Use an even lattice side between 10 and 1024");
    constexpr double pitch = 4.27;
    const int layers = side / 2;
    const int molecules = layers * side * side;
    const int n = 3 * molecules;
    cpu::Frame x(n);
    x.box = cpu::Box::orthorhombic(pitch * side, pitch * side, pitch * layers);
    x.block("atoms").insert("solute", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    constexpr double charge[] = {.12, -.18, .06};
    constexpr double offsets[][3] = {{0., 0., 0.}, {1.45, .1, 0.}, {-.18, 1.54, .15}};
    for (int i = 0; i < n; ++i)
    {
        const int molecule = i / 3;
        const int type = i % 3;
        const int layer = molecule / side / side;
        x.span(kAtom_tag)[i] = i + 1;
        x.span(kAtom_type)[i] = type;
        x.span(cpu::path::kAtomSolute)[i] = molecule % 4 == 0 ? 1 : 0;
        x.span(kAtom_charge)[i] = charge[type];
        x.span(kAtom_mass)[i] = 12;
        x.span(kAtom_x)[i] = pitch * (.5 + molecule % side) + offsets[type][0];
        x.span(kAtom_y)[i] = pitch * (.5 + molecule / side % side) + offsets[type][1];
        x.span(kAtom_z)[i] = pitch * (.5 + layer) + offsets[type][2] + .08 * std::sin(.17 * i);
    }
    x.rebuild_tag_index(0, n);
    for (int i = 1; i <= n; i += 3)
    {
        x.add_bond(i, i + 1, 1);
        x.add_bond(i, i + 2, 2);
    }
    cpu::path::Rest2 h{300,
                       {{0, 0, .005, 2.1},
                        {0, 1, .007, 2.3},
                        {0, 2, .009, 2.5},
                        {1, 1, .012, 2.4},
                        {1, 2, .006, 2.2},
                        {2, 2, .008, 2.6}},
                       9,
                       14.3996454784255,
                       {{1, {.45, 1.4}}, {2, {.27, 1.5}}}};
    h.evaluate(x, .25);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        const auto forces = x.span(key);
        for (int i = 0; i < n; ++i)
            sum += forces[i];
        s.check_invariant(key.key, sum, 1e-12 * n, "eV/Å", "Internal forces sum to zero");
    }
    s.metric("atoms", n, "count");
    s.metric("bonds", 2 * molecules, "count");
    if (s.variant() == "evaluate")
    {
        auto run = [&] { h.evaluate(x, .25); };
        s.warmup(run);
        s.measure(1, "evaluation", run);
        return;
    }

    auto y = x;
    for (int i = 0; i < n; ++i)
        y.span(kAtom_y)[i] += .06 * std::cos(.31 * i);
    const auto initial_x = x;
    const auto initial_y = y;
    const auto decision = h.attempt(x, y, 1, .25, 0);
    s.check_invariant("exchange", x.meta.get(kEnergy) - decision.ui_y, 0, "eV",
                      "Zero draw exchanges the configurations");
    auto run = [&] { h.attempt(x, y, 1, .25, 0); };
    auto reset = [&] {
        x = initial_x;
        y = initial_y;
    };
    s.warmup([&] {
        reset();
        run();
    });
    s.measure({.unit = "attempt", .run = run, .reset = reset, .subtract = {}, .recorded = {}});
}
} // namespace
