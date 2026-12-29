/// @brief Displacement and work limited Verlet dynamics of liquid argon.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(
    s, {"md.adaptive-timestep-cpu", Backend::cpu, Scope::steady_loop, "Adaptive Verlet on periodic argon", {"lj"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("choose a lattice side in [6,1290]");
    auto frame = liquid::make_liquid(side, 0.8 / std::pow(liquid::kSigma, 3), false);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 1.0});
    sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    sim.set_integrator(cpu::md::VelocityVerlet{0.002});
    sim.set_adaptive_timestep(0.03, 1, {}, 0.002, 0.001);
    sim.build();
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    s.metric("warm_dt", sim.timestep(), "ps");
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("final_energy", frame.meta.get(kEnergy), "eV");
    s.metric("final_dt", sim.timestep(), "ps");
    s.metric("elapsed", sim.time(), "ps");
    s.check_invariant("interval_ceiling", std::max(0.0, sim.timestep() - 0.002), 0, "ps",
                      "the selected interval cannot exceed tmax");
}
} // namespace
