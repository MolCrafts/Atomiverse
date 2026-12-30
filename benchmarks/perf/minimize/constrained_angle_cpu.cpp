// atv_perf run --case minimize.constrained-angle-cpu --size 16666 --threads 1 --warmup 1 --repeats 5
// 49,998 atoms, fresh displaced trimers, 29 iterations to 1e-10 eV/A and 1e-12 rad.
// AMD EPYC 9655, one busy thread, load 159-173. Best of three warm rounds:
// native 0.264157 s (five repeats per round), Python Minimize.run(frame, 500) 0.224408 s.
// Closed-form harmonic minimum, no reference runtime.
#include "../core/perf.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"minimize.constrained-angle-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Constrained harmonic trimers with free bond lengths",
                  {"trimers"},
                  0.1,
                  1e-8})
{
    log_init(LogConfig{.level = spdlog::level::warn});
    const int count = s.size(16666);
    if (count < 1 || count > std::numeric_limits<int>::max() / 3)
        throw UsageError("Supply a positive trimer count within local atom capacity");
    const int n = 3 * count;
    cpu::Frame start(n);
    start.box = cpu::Box::cubic(5. * std::max(26, (count + 675) / 676));
    constexpr double dx[] = {0.12, 0., 1.8};
    constexpr double dy[] = {1.15, 0., 0.};
    for (int i = 0; i < n; ++i)
    {
        const int m = i / 3;
        start.span(kAtom_tag)[i] = i + 1;
        start.span(kAtom_mass)[i] = 12;
        start.span(kAtom_x)[i] = 1. + 5 * (m % 26) + dx[i % 3];
        start.span(kAtom_y)[i] = 1. + 5 * (m / 26 % 26) + dy[i % 3];
        const int layer = m / 676;
        start.span(kAtom_z)[i] = 1. + 5 * layer;
    }
    start.clear_tag_index();
    start.rebuild_tag_index(0, n);
    for (int i = 1; i <= n; i += 3)
    {
        start.add_bond(i, i + 1, 1);
        start.add_bond(i + 1, i + 2, 2);
        start.add_angle(i, i + 1, i + 2, 1);
    }
    constexpr double right = std::numbers::pi / 2;
    cpu::minimizer::Minimize driver;
    if (s.threads() > 0)
        driver.set_threads(s.threads());
    driver.set_units("metal");
    driver.set_optimizer(cpu::minimizer::ProjectedGradient({}, 0.1, 0.2, 1e-12, 32, 32, {{1, right}}));
    driver.add_criterion(cpu::minimizer::DistanceConverged{1e-10});
    driver.set_evaluator(cpu::BondHarmonic{{0, 2, 2, 2}, {0, 1, 2, 1.5}});
    driver.set_evaluator(cpu::AngleHarmonic{{0, 1, 2}, {0, right - 0.25, right + 0.125}});
    driver.build();
    auto frame = start;
    BigInt iterations = 0;
    auto run = [&] {
        iterations = driver.run(frame, 500);
        if (!driver.converged())
            throw std::runtime_error("Constrained trimers did not converge");
    };
    s.warmup([&] {
        frame = start;
        run();
    });
    s.measure(
        {.units = 1, .unit = "call", .run = run, .reset = [&] { frame = start; }, .subtract = {}, .recorded = {}});
    s.metric("atoms", n, "count");
    s.metric("iterations", iterations, "count");
    s.check_oracle("energy", frame.meta.get(kEnergy), count / 16., 0, 1e-8, "eV",
                   "Harmonic minimum with free lengths and a fixed bend strained by 1/4 rad");
}
} // namespace
