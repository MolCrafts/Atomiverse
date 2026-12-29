/// @brief Release per-atom springs in a thermal liquid over one Verlet trajectory.
// atv_perf run --case md.spring-self-ramp-cpu --size 36 --steps 100 --threads 1
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/fix_spring_self.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s,
              {"md.spring-self-ramp-cpu", Backend::cpu, Scope::warm_e2e, "Linear spring release in LJ liquid", {"lj"}})
{
    const BigInt steps = s.steps(100);
    if (steps < 2)
        throw UsageError("spring release needs at least two steps");
    const auto initial = component::liquid(s.size(36));
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::FixSpringSelf spring(4, 0, 0, steps);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{component::kLiquid.dt});
    sim.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    sim.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    sim.on(md::Phase::post_force).add_ref(spring, spring.default_bindings().front().order);
    sim.build();
    sim.run(frame, steps / 2);
    const double halfway = spring.last_energy();
    s.check_invariant("active", std::isfinite(halfway) && halfway > 0 ? 0 : 1, 0, "flag",
                      "The spring stores energy during release");
    Timer timer(s, sim, frame, steps);
    timer.set_reset([&] {
        // Switching frames resets the step clock and recaptures origins on each sample.
        sim.run(restart, 0);
        frame = initial;
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("potential_energy", frame.meta.get(kEnergy), "lj");
    bool finite = std::isfinite(frame.meta.get(kEnergy));
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
    {
        finite =
            finite && std::ranges::all_of(component::values(frame, key), [](double v) { return std::isfinite(v); });
    }
    s.check_invariant("finite", finite ? 0 : 1, 0, "flag", "Finite positions, velocities and energy");
    s.check_invariant("released", std::abs(spring.last_energy()), 0, "lj", "Zero spring energy at the final step");
}
} // namespace
