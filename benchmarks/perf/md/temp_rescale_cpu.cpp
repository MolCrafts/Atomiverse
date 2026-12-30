/// @brief Whole velocity Verlet loop with deterministic temperature corrections.
// atv_perf run --case md.temp-rescale-cpu --size 36 --steps 100 --threads 1
// Start both Python drivers from component::liquid(36), density 0.8, unit masses.
// LAMMPS 2025-07-22: shifted lj/cut 2.5, skin 0.3, timestep 0.002, fix nve and
// fix bath all temp/rescale 10 1 1 0.001 0.5. Warm up 100 steps, then alternate
// five 100-step runs on one thread. See benchmarks/results.csv for the comparison.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/temp_rescale.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.temp-rescale-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet with periodic temperature rescaling in an LJ liquid",
                  {"lj"}})
{
    auto frame = component::liquid(s.size(36));
    cpu::md::TempRescale bath{10, 1, 1, 0.001, 0.5};
    cpu::md::MD md;
    component::mount<component::Cpu>(md, bath, component::kLiquid.dt);
    md.run(frame, 0);
    Timer timer(s, md, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    const int n = frame.nlocal();
    double twice_kinetic = 0;
    for (const auto& key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        for (double v : component::values(frame, key))
            twice_kinetic += v * v;
    }
    s.check_invariant("kinetic", (0.5 * twice_kinetic - frame.meta.get(kKinetic)) / n, 1e-10, "lj/atom",
                      "Published kinetic energy matches the rescaled velocities");
    s.metric("atoms", n, "count");
    s.metric("bath_energy", frame.meta.get(kThermostatEnergy), "lj");
}
} // namespace
} // namespace atv_perf
