/// @brief Velocity Verlet in a liquid compressed between two LJ 9-3 planes.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// 46,656 atoms at density 0.8, shifted LJ (2.5, skin 0.3), dt 0.002. After 100 fixed-wall
// steps, move both faces inward by 0.1 in 100 steps from the same warm state each time.
// atv_perf run --case md.wall-lj93-moving-cpu --threads 1 --warmup 1 --repeats 1
// Best of five alternating trials on one AMD EPYC 9655 thread, one-minute load 132–137.
// Native 0.659751 s, Python MD.run(frame, 100) 0.636193 s, LAMMPS 22 Jul 2025 Update 4 run 100 2.51078 s.
ATV_PERF_CASE(
    s, {"md.wall-lj93-moving-cpu", Backend::cpu, Scope::steady_loop, "LJ slab with two moving LJ 9-3 faces", {"slab"}})
{
    const int side = s.size(36);
    auto initial = component::open_liquid(side);
    const double length = initial.box.length(0);
    // Center the outer layers half a lattice spacing from each face.
    for (auto& x : component::values(initial, kAtom_x))
        x += length / side / 2 - 0.25;

    const auto prepare = [](cpu::md::MD& sim, cpu::md::FixWallLJ93& low, cpu::md::FixWallLJ93& high) {
        sim.set_units("lj");
        sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
        sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
        sim.set_integrator(cpu::md::VelocityVerlet{component::kOpenLiquid.dt});
        sim.set_observer_ref(low);
        sim.set_observer_ref(high);
        sim.build();
    };
    {
        cpu::md::FixWallLJ93 left(0, -1, 0, 1, 0.6, component::kLjCutoff);
        cpu::md::FixWallLJ93 right(0, 1, length, 1, 0.6, component::kLjCutoff);
        cpu::md::MD melt;
        prepare(melt, left, right);
        melt.run(initial, component::kOpenLiquid.steps);
    }

    const BigInt steps = s.steps(component::kOpenLiquid.steps);
    constexpr double travel = 0.1;
    cpu::md::FixWallLJ93 low(0, -1, 0, 1, 0.6, component::kLjCutoff, travel, 0, steps);
    cpu::md::FixWallLJ93 high(0, 1, length, 1, 0.6, component::kLjCutoff, length - travel, 0, steps);
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::MD sim;
    prepare(sim, low, high);
    Timer timer(s, sim, frame, steps);
    timer.set_reset([&] {
        // A fresh Frame restarts the step counter and the two ramps.
        sim.run(restart, 0);
        frame = initial;
        sim.run(frame, 0);
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("potential", frame.meta.get(kEnergy), "eps");
    s.metric("low", low.last_reaction(), "eps/sigma");
    s.metric("high", high.last_reaction(), "eps/sigma");
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0, "count", "Finite positions and velocities");
    const bool finite = std::isfinite(frame.meta.get(kEnergy)) && std::isfinite(low.last_reaction()) &&
                        std::isfinite(high.last_reaction());
    const auto [xmin, xmax] = std::ranges::minmax(component::values(frame, kAtom_x));
    s.check_invariant("confinement", finite && xmin > travel && xmax < length - travel ? 0 : 1, 0, "flag",
                      "Finite energy and reactions with every atom between the final planes");
}
} // namespace
