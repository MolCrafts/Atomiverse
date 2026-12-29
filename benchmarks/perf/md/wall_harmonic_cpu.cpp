/// @brief Velocity Verlet in a Lennard-Jones liquid confined between harmonic planes.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s,
              {"md.wall-harmonic-cpu", Backend::cpu, Scope::steady_loop, "LJ liquid between harmonic walls", {"slab"}})
{
    auto frame = component::open_liquid(s.size(36));
    cpu::md::FixWallHarmonic low(0, -1, 0, 16, 1);
    cpu::md::FixWallHarmonic high(0, 1, frame.box.length(0), 16, 1);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    sim.set_integrator(cpu::md::VelocityVerlet{component::kOpenLiquid.dt});
    sim.set_observer_ref(low);
    sim.set_observer_ref(high);
    sim.build();
    Timer timer(s, sim, frame, s.steps(component::kOpenLiquid.steps));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("potential", frame.meta.get(kEnergy), "eps");
    s.check_invariant("nonfinite", component::count_nonfinite(frame), 0, "count", "Finite positions and velocities");
    const bool confined = std::isfinite(frame.meta.get(kEnergy)) && std::isfinite(low.last_reaction()) &&
                          std::isfinite(high.last_reaction()) && low.last_reaction() < 0 && high.last_reaction() > 0;
    s.check_invariant("confinement", confined ? 0 : 1, 0, "flag", "Finite energy and outward wall reactions");
}
} // namespace
