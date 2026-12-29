/// @brief Sparse charge assignment on a liquid, timed inside the matched Coulomb split.
#include "atomiverse/cpu/longrange/pppm.h"
#include "host.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::component;

// Compare only mesh launches with the Kspace timer of pppm/cg 1e-5 0.125
// (ik, fixed mesh and splitting below). The melt and real-space half are untimed.
ATV_PERF_CASE(s, {"component.kspace.pppm-charge-subset-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Charge threshold on the ik PPPM mesh in a sparse electrolyte",
                  {"default"}})
{
    auto frame = liquid(s.size(36));
    {
        Cpu::VelocityVerlet verlet{kLiquid.dt};
        Cpu::MD melt;
        mount<Cpu>(melt, verlet, kLiquid.dt);
        melt.run(frame, kLiquid.steps);
    }
    auto charges = values(frame, kAtom_charge);
    std::ranges::fill(charges, 0.0);
    const auto pairs = std::ssize(charges) / 20;
    std::fill_n(charges.begin(), pairs, 0.75);
    std::fill_n(charges.begin() + pairs, pairs, -0.75);
    std::mt19937_64 rng(37291); // NOLINT(bugprone-random-generator-seed): reproducible site selection
    std::ranges::shuffle(charges, rng);

    cpu::KSpacePPPM mesh{kSplitting, {48, 48, 48}, 5, std::nullopt, 0.125};
    Cpu::MD md;
    mount<Cpu>(md, mesh, 1e-12);
    Timer timer(s, md, mesh, frame, s.steps(40));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("charged", 2 * pairs, "count");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0.0, "count", "finite positions and velocities");
}
} // namespace
