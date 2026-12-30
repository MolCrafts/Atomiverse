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

// 100 energy and force evaluations at the same 50,653 jittered sites, with 512
// centers and 50,141 partners. Reduced density 0.8 and cutoff 2.5 sigma.
// atv_perf run --case sampling.coordination-cv-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating warm samples on AMD EPYC 9655, one thread each, load
// 118-222 on 384 logical CPUs. Native 1.78978 s, Python Evaluate.run with force
// extraction 2.38834 s, OpenMM 8.6.1.dev-b399af4 CPU getState 21.2185 s.
// CustomCVForce used one switched constant interaction group, CutoffPeriodic,
// no exclusions or tail correction and Threads=1 in both contexts.
ATV_PERF_CASE(s, {"sampling.coordination-cv-cpu", Backend::cpu, Scope::steady_loop, "Smooth coordination umbrella", {}})
{
    constexpr int side = 37;
    constexpr int n = side * side * side;
    constexpr int centers = 512;
    constexpr double sigma = 3.; // angstroms
    constexpr double cutoff = 2.5 * sigma;
    const double step = sigma * std::cbrt(1 / .8);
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

    cpu::bias::HarmonicBias window(cpu::bias::CoordinationCV(2.5, cutoff), 2.5, 1.25);
    cpu::Evaluate driver;
    driver.set_units("real");
    driver.set_neighbor(cpu::NeighborList<>{cutoff, 1.875});
    driver.set_evaluator_ref(window);
    driver.build();
    Timer timer(s, driver, f, 100);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    // Evaluate the shorter quintic tail to avoid cancellation near cutoff.
    constexpr auto source = "OpenMM 8.6.1.dev-b399af4 Reference, 37^3 sites, seed 42, rho*=0.8, switch 2.5 to 7.5 A";
    s.check_oracle("coordination", window.last_cv(), 8394.384881534943, 0., 1e-8, "count", source);
    s.check_oracle("energy", f.meta.get(kEnergy), 88055891.42454822, 0., 1e-8, "kcal/mol", source);
    double force2 = 0;
    for (const auto& axis : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto values = f.span(axis);
        for (int i = 0; i < n; ++i)
            force2 += values[i] * values[i];
    }
    s.check_oracle("squared_force_norm", force2, 600972725669.5063, 0., 1e-8, "(kcal/mol/A)^2", source);
}
} // namespace
