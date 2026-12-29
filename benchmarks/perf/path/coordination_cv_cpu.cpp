#include "../core/timer.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

#include <cmath>
#include <cstdint>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case sampling.coordination-cv-cpu --threads 1 --warmup 1 --repeats 5
// OpenMM 8.6.1.dev-b399af4, CustomCVForce with one switched constant interaction group,
// CutoffPeriodic, no exclusions or long-range correction. Evaluate energy and forces
// at the same jittered sites, with 512 centers and 50,141 partners.
// AMD EPYC 9655, one thread, load 170-174 on 384 logical CPUs. Best of five alternating
// evaluations after warm-up (five calls with --repeats 1): native 0.0290682 s,
// Python Evaluate.run including force extraction 0.0326662 s, OpenMM CPU getState
// with energy and forces 0.300657 s. Both contexts used Threads=1.
ATV_PERF_CASE(s, {"sampling.coordination-cv-cpu", Backend::cpu, Scope::warm_e2e, "Smooth coordination umbrella", {}})
{
    constexpr int side = 37;
    constexpr int n = side * side * side;
    constexpr int centers = 512;
    const double step = std::cbrt(1 / .02071);
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(step * side);
    f.block("atoms").insert(cpu::kAtomGroupMask.key,
                            {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    auto mask = f.span(cpu::kAtomGroupMask);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto mass = f.span(kAtom_mass);
    auto tags = f.span(kAtom_tag);
    auto types = f.span(kAtom_type);
    std::uint32_t state = 42;
    auto coordinate = [&](int index) {
        state = 1664525U * state + 1013904223U;
        return (index % side + .5 + .2 * (state / 4294967296. - .5)) * step;
    };
    for (int i = 0; i < n; ++i)
    {
        x[i] = coordinate(i);
        y[i] = coordinate(i / side);
        z[i] = coordinate(i / (side * side));
        mass[i] = 39.948;
        tags[i] = i + 1;
        types[i] = 1;
        mask[i] = 2;
    }
    for (int i = 0; i < centers; ++i)
        mask[i * n / centers] = 1;

    cpu::bias::HarmonicBias window(cpu::bias::CoordinationCV(2.5, 7.5), 2.5, 1.25);
    cpu::Evaluate driver;
    driver.set_units("real");
    driver.set_neighbor(cpu::NeighborList<>{7.5, 1.875});
    driver.set_evaluator_ref(window);
    driver.build();
    Timer timer(s, driver, f, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    // Reference uses the equivalent short-tail quintic to avoid cancellation
    // in the derivative at 7.499659 A. CPU timing uses the built-in switch.
    constexpr auto source = "OpenMM 8.6.1.dev-b399af4 Reference, 37^3 sites, seed 42, switch 2.5 to 7.5 A";
    s.check_oracle("coordination", window.last_cv(), 5888.886728414849, 0., 1e-8, "count", source);
    s.check_oracle("energy", f.meta.get(kEnergy), 43330332.807224385, 0., 1e-8, "kcal/mol", source);
    double force2 = 0;
    for (const auto& axis : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto values = f.span(axis);
        for (int i = 0; i < n; ++i)
            force2 += values[i] * values[i];
    }
    s.check_oracle("squared_force_norm", force2, 246989597189.2362, 0., 1e-8, "(kcal/mol/A)^2", source);
}
} // namespace
