/// @brief Whole velocity Verlet loop with deterministic temperature corrections.
// atv_perf run --case md.temp-rescale-cpu --size 36 --steps 100 --threads 1
// Same liquid (46,656 atoms, density 0.8), 100 warm-up then 100 timed steps via both Python APIs.
// AMD EPYC 9655, one thread, best of five alternating runs. Atomiverse 0.743735 s, LAMMPS 2025-07-22
// (fix nve and fix temp/rescale 2 1 1 0.001 0.5) 1.400671 s.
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
    cpu::md::MD md;
    md.set_units("lj");
    md.set_neighbor(cpu::NeighborList<>{component::kLjCutoff, component::kSkin});
    md.set_evaluator(cpu::PairLJCut{1, 1, component::kLjCutoff});
    md.set_integrator(cpu::md::VelocityVerlet{0.002});
    md.set_thermostat(cpu::md::TempRescale{2, 1, 1, 0.001, 0.5});
    md.build();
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
