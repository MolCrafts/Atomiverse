/// @brief Whole velocity Verlet loop with deterministic temperature corrections.
// atv_perf run --case md.berendsen-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 1
// Each sample starts from component::liquid(36), 46,656 unit masses at density 0.8.
// LAMMPS 2025-07-22: shifted lj/cut 2.5, skin 0.3, timestep 0.002, fix nve and
// fix bath all temp/berendsen 1 1 0.2. Warm up 100 steps, then alternate
// five samples per driver on one thread. AMD EPYC 9655 96-Core Processor,
// best 100 steps in seconds: atv_perf 0.609114, Python MD 0.653835, LAMMPS 1.67256.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/berendsen.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.berendsen-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet with Berendsen coupling in an LJ liquid",
                  {"lj"}})
{
    auto frame = component::liquid(s.size(36));
    cpu::md::Berendsen bath{1, 0.2, component::kLiquid.dt};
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
