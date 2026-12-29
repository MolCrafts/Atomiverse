#include "../core/perf.h"
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/minimize/internal/search_axes.h"
#include "atomiverse/cpu/path/dimer.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace
{
using namespace ATV;
using namespace atv_perf;
using cpu::minimizer::internal::axis_columns;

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

// atv_perf run --case path.dimer-cpu --size 12544 --threads 1 --warmup 1 --repeats 5
// AMD EPYC 9655, one thread, load 230 on 384 logical CPUs. Best of five for
// 46 iterations was 0.151835 s native and 0.247846 s in Python with the same
// start and H in a NumPy callback. Both time search.run(frame, 200) including
// writeback, with the start copied before timing. The saddle is analytic.
ATV_PERF_CASE(s, {"path.dimer-cpu", Backend::cpu, Scope::warm_e2e, "Dimer on a collective saddle", {}})
{
    const int n = s.size(12544);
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

class AnchoredStretches final : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "anchored_stretches"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        const auto x = f.span(kAtom_x);
        const auto z = f.span(kAtom_z);
        auto fx = f.span(kAtom_fx);
        auto fz = f.span(kAtom_fz);
        double energy = 0;
        const int n = f.nlocal();
        for (int i = 0; i < n; i += 4)
        {
            const double dx = x[i] - x[i + 1] - 4;
            const double dz = z[i] - z[i + 1];
            const double k = i == 0 ? -1 : 1;
            energy += k * dx * dx - 3 * dz * dz + 3 * dz;
            fx[i] -= 2 * k * dx;
            fx[i + 1] += 2 * k * dx;
            fz[i] += 6 * dz - 3;
            fz[i + 1] -= 6 * dz - 3;
        }
        f.meta.get(kEnergy) += energy;
    }
};

// atv_perf run --case path.dimer-fixed-axes-cpu --size 65536 --threads 1 --warmup 1 --repeats 5
// Each four-site group has one free x stretch starting at +0.05 Å. Only the first
// is unstable. The closed-form saddle has zero free force and opposite z reactions
// of magnitude 3 eV/Å.
// AMD EPYC 9655, one thread, load 177.94. 65,536 sites, 129 iterations,
// seed 42 and both tolerances 1e-10 eV/Å. Best of three rounds of five native
// searches was 0.140049338 s. Best of five was 1.197596421 s
// through atv.path.Dimer.run with a vectorized Python callback.
ATV_PERF_CASE(s, {"path.dimer-fixed-axes-cpu", Backend::cpu, Scope::warm_e2e, "Dimer with fixed axes", {"quadratic"}})
{
    const int n = s.size(65536);
    if (n % 4 != 0)
        throw UsageError("--size must be a multiple of four sites");
    const int groups = n / 4;
    const int side = static_cast<int>(std::ceil(std::sqrt(groups)));
    cpu::Frame initial(n);
    initial.box = cpu::Box::cubic(std::max(64, 4 * side));
    initial.block("atoms").insert("fixed", {.dtype = ColDType::Int});
    initial.blocks.emplace("fixed_axes", cpu::Block(groups));
    for (const auto& key : axis_columns)
        initial.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
    constexpr double offsets[]{8.05, 4, 6, 10};
    for (int i = 0; i < n; ++i)
    {
        const int g = i / 4;
        const int layer = g / side;
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_x)[i] = offsets[i % 4];
        initial.span(kAtom_y)[i] = 1 + 3 * (g % side);
        initial.span(kAtom_z)[i] = 1 + 3 * layer;
        initial.span(minimizer::kAtomFixed)[i] = static_cast<int>(i % 4 != 0);
        if (i % 4 == 0)
        {
            initial.span(axis_columns[0])[g] = i + 1;
            initial.span(axis_columns[1])[g] = 0;
            initial.span(axis_columns[2])[g] = 1;
            initial.span(axis_columns[3])[g] = 1;
        }
    }

    cpu::path::Dimer search(.01, .05, 8, 1e-10, 1e-10, 42);
    search.set_units("metal");
    search.set_evaluator(AnchoredStretches{});
    cpu::Frame frame;
    BigInt iterations = 0;
    auto reset = [&] { frame = initial; };
    // The initial distance is 0.05 sqrt(groups) Å with a 0.05 Å step cap.
    // Allow twice that many steps and a final midpoint check.
    const BigInt budget = 2 * side + 1;
    auto run = [&] { iterations = search.run(frame, budget); };
    s.warmup([&] {
        reset();
        run();
    });
    s.measure({.units = 1, .unit = "search", .run = run, .reset = reset, .subtract = {}, .recorded = {}});
    int moved = 0;
    double error = 0;
    for (int i = 0; i < n; ++i)
    {
        if ((i % 4 != 0 && frame.span(kAtom_x)[i] != initial.span(kAtom_x)[i]) ||
            frame.span(kAtom_y)[i] != initial.span(kAtom_y)[i] || frame.span(kAtom_z)[i] != initial.span(kAtom_z)[i])
            ++moved;
        constexpr double reaction[]{-3, 3, 0, 0};
        error = std::max(error, std::abs(frame.span(kAtom_fz)[i] - reaction[i % 4]));
    }
    s.metric("atoms", n, "count");
    s.metric("iterations", iterations, "count");
    s.check_invariant("locks", moved, 0, "count", "All fixed coordinates retain their initial values");
    s.check_invariant("convergence", search.converged() ? 0 : 1, 0, "count", "Search reached the constrained saddle");
    s.check_invariant("free force", search.max_force(), 1e-10, "eV/Å", "Free midpoint force norm");
    s.check_invariant("reaction", error, 1e-10, "eV/Å", "Physical z forces on both ends");
}
} // namespace
