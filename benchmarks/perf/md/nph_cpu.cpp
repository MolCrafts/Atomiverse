/// @brief Isotropic pressure integration with optional weak temperature coupling.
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
