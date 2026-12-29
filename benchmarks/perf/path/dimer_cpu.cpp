#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/path/dimer.h"

#include <cmath>
#include <string>

namespace
{
using namespace ATV;
using namespace atv_perf;

// H = I - 3aaᵀ has one unstable mode, a_i = (1,2,2)/(3√N).
// Two linear passes give E = rᵀHr/2 and F = -Hr without forming H.
class CollectiveSaddle final : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "collective_saddle"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        const int n = f.nlocal();
        const auto x = f.span(kAtom_x);
        const auto y = f.span(kAtom_y);
        const auto z = f.span(kAtom_z);
        double projection = 0;
        double norm2 = 0;
        for (int i = 0; i < n; ++i)
        {
            projection += x[i] + 2 * y[i] + 2 * z[i];
            norm2 += x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        }
        const double shift = projection / (3. * n);
        f.meta.get(kEnergy) += .5 * (norm2 - projection * shift);
        auto fx = f.span(kAtom_fx);
        auto fy = f.span(kAtom_fy);
        auto fz = f.span(kAtom_fz);
        for (int i = 0; i < n; ++i)
        {
            fx[i] += shift - x[i];
            fy[i] += 2 * shift - y[i];
            fz[i] += 2 * shift - z[i];
        }
    }
};

// atv_perf run --case path.dimer-cpu --threads 1 --warmup 1 --repeats 5
// 256 sites, 46 iterations. Python uses the same starting coordinates and
// H with a NumPy callback. Time search.run(frame, 200) including writeback,
// copying the start before each call. AMD EPYC 9655, one thread, load 165
// on 384 logical CPUs. Best of five after one warm-up was 0.004301 s native
// and 0.009460 s Python. The closed-form saddle has no reference runtime.
ATV_PERF_CASE(s, {"path.dimer-cpu", Backend::cpu, Scope::warm_e2e, "Dimer on a collective saddle", {}})
{
    const int n = s.size(256);
    cpu::Frame start(n);
    start.box = cpu::Box::cubic(20);
    const double scale = 1 / (3 * std::sqrt(n));
    for (int i = 0; i < n; ++i)
    {
        const double v = i % 2 == 0 ? .16 : -.16;
        start.span(kAtom_x)[i] = (.06 + 2 * v - .10) * scale;
        start.span(kAtom_y)[i] = (.12 + v + .10) * scale;
        start.span(kAtom_z)[i] = (.12 - 2 * v - .05) * scale;
        start.span(kAtom_tag)[i] = i + 1;
    }
    cpu::path::Dimer search(.01, .025, 64, 1e-12, 1e-13, 42);
    search.set_units("metal");
    search.set_evaluator(CollectiveSaddle{});
    cpu::Frame frame;
    BigInt iterations = 0;
    auto run = [&] { iterations = search.run(frame, 200); };
    auto reset = [&] { frame = start; };
    s.warmup([&] {
        reset();
        run();
    });
    s.measure({.unit = "search", .run = run, .reset = reset, .subtract = {}, .recorded = {}});
    s.metric("atoms", n, "count");
    s.metric("iterations", iterations, "count");
    s.check_invariant("saddle", search.converged() ? 0 : 1, 0, "count", "Negative curvature and both tolerances");
    s.check_invariant("energy", frame.meta.get(kEnergy), 1e-12, "eV", "Zero at the origin");
    s.check_invariant("force", search.max_force(), 1e-13, "eV/A", "Full midpoint force norm");
}
} // namespace
