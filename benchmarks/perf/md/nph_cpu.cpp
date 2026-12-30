/// @brief Isotropic pressure integration with optional weak temperature coupling.
// atv_perf run --case md.nph-cpu --variant bath --size 36 --steps 100 --threads 1 --warmup 1 --repeats 1
// 46,656 atoms, density 0.8, shifted LJ 2.5, skin 0.3, dt 0.002, P 0.002, tau_P 0.5, pchain 3.
// LAMMPS 22 Jul 2025 Update 4, fix nph iso, origin fixed, thermo 1, optional temp/berendsen 0.8 0.8 0.04.
// AMD EPYC 9655, one thread each, best seconds after 100 warm-up steps in five alternating trials.
//                            atv_perf   Python MD.run   LAMMPS
// --variant bath             0.489512   0.502079        1.82100
// --variant plain            0.530563   0.550836        1.94570
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.nph-cpu", Backend::cpu, Scope::steady_loop, "Isotropic NPH on an LJ liquid", {"plain", "bath"}})
{
    auto frame = component::liquid(s.size(36));
    constexpr double dt = component::kLiquid.dt;
    cpu::md::NoseHooverNH nph{0, 0, 0.002, 0.5, dt};
    cpu::md::MD md;
    if (s.variant() == "bath")
        md.set_thermostat(cpu::md::Berendsen{0.8, 0.04, dt});
    component::mount<component::Cpu>(md, nph, dt);
    md.run(frame, 0);
    Timer timer(s, md, frame, s.steps(100));
    timer.warmup();
    timer.measure();

    const auto& kinetic = frame.meta.get(kStressKinetic);
    const double trace = kinetic[0] + kinetic[1] + kinetic[2];
    s.check_invariant("kinetic", (0.5 * trace - frame.meta.get(kKinetic)) / frame.nlocal(), 1e-10, "lj/atom",
                      "Kinetic stress and energy refer to the same completed step");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("volume", frame.box.volume(), "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.metric("bath_energy", frame.meta.get(kThermostatEnergy), "lj");
}
} // namespace
} // namespace atv_perf
