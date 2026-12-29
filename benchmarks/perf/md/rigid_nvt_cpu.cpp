/// @brief Mixed dimers and bent trimers at reduced density 0.8, with shifted 12-6 interactions.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/rigid_nvt.h"
#include "atomiverse/cpu/frame/body_id.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <array>
#include <cmath>

namespace
{
using namespace atv_perf;
using namespace ATV;

ATV_PERF_CASE(s, {"md.rigid-nvt-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Rigid dimers and trimers in a periodic LJ fluid",
                  {"mixed"}})
{
    const int side = s.size(40);
    if (side < 20 || side % 20 || side > 1280)
        throw UsageError("Rigid NVT needs a multiple of 20 in [20,1280]");
    const int height = side * 3 / 4;
    const int n = side * side * height;
    const double a = std::cbrt(1.25);
    cpu::Frame frame(n);
    frame.box = cpu::Box::orthorhombic(a * side, a * side, a * height);
    frame.block("atoms").insert("body_id", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    constexpr std::array tile{1, 1, 2, 2, 3, 1, 4, 4, 3, 3};
    for (int i = 0; i < n; ++i)
    {
        const int x = i % side;
        const int y = i / side % side;
        const int z = i / side / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(cpu::kAtomBodyId)[i] =
            4 * ((z * (side / 2) + y / 2) * (side / 5) + x / 5) + tile[(y % 2) * 5 + x % 5];
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = a * (x + 0.5);
        frame.span(kAtom_y)[i] = a * (y + 0.5);
        frame.span(kAtom_z)[i] = a * (z + 0.5);
    }
    const std::array velocity{kAtom_vx, kAtom_vy, kAtom_vz};
    constexpr std::array rates{1.7, 2.3, 0.83};
    for (int k = 0; k < 3; ++k)
    {
        auto v = frame.span(velocity[k]);
        double sum = 0;
        for (int i = 0; i < n; ++i)
        {
            v[i] = 1.4 * std::sin((i + 1) * rates[k]);
            sum += v[i];
        }
        for (int i = 0; i < n; ++i)
            v[i] -= sum / n;
    }
    cpu::md::RigidNVT rigid(0.8, 0.05, 0.001);
    cpu::md::MD driver;
    driver.set_units("lj");
    driver.set_integrator_ref(rigid);
    driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3, 1, 0, true});
    driver.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    driver.run(frame, 0);
    Timer timer(s, driver, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    double kinetic = 0;
    for (const auto& key : velocity)
    {
        const auto v = frame.span(key);
        for (int i = 0; i < n; ++i)
            kinetic += 0.5 * v[i] * v[i];
    }
    s.check_invariant("kinetic", (kinetic - rigid.translational_energy() - rigid.rotational_energy()) / n, 1e-10,
                      "lj/atom", "Atomic kinetic energy equals the sum over rigid modes");
}
} // namespace
