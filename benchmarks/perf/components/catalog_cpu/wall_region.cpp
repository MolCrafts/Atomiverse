/// @brief Wall-only and full Verlet timings for a cylindrical pore.
#include "../case_cpu.h"
#include "../pore.h"
#include "atomiverse/cpu/dynamics/fix_wall_region.h"
#include <optional>

namespace
{
using namespace atv_perf;
using namespace atv_perf::component;

ATV_COMPONENT("wall.region", kPore,
              backend::md::FixWallRegion{{pore_center, pore_center, 0}, 20 * pore_spacing, "in", 10, 1, 2});

// The full Verlet call includes neighbor construction and shifted LJ forces.
// Keep that timing separate from the wall-only component clock.
ATV_PERF_CASE(s, {"md.wall-region-cpu", Backend::cpu, Scope::warm_e2e, "LJ fluid in a cylindrical pore", {"default"}})
{
    const auto start = pore(s.size(kPore.side));
    auto frame = start;
    std::optional<ATV::cpu::Frame> restart;
    if (s.timing() != ATV::ProfileLevel::off)
        restart.emplace(start);
    ATV::cpu::md::FixWallRegion wall({pore_center, pore_center, 0}, 20 * pore_spacing, "in", 10, 1, 2);
    Cpu::MD md;
    mount<Cpu>(md, wall, kPore.dt);
    Timer timer(s, md, frame, s.steps(kPore.steps));
    timer.set_reset([&] {
        // Switching frames ends the trajectory without discarding earlier profile samples.
        if (restart)
        {
            md.run(*restart, 0);
        }
        else
        {
            md.shutdown();
            s.instrument(md); // A fresh CPU runtime defaults to component profiling.
        }
        frame = start;
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("wall_energy", wall.last_energy(), "eps");
    s.metric("energy", frame.meta.get(ATV::kEnergy), "eps");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0, "count", "finite positions and velocities");
}
} // namespace
