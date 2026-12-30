/// @brief Neutral shielded charge updates in freely moving periodic water.
// atv_perf run --case md.qeq-shielded-cpu --size 26 --steps 5 --threads 1 --warmup 0 --repeats 1
// 52,728 atoms, fresh inputs, setup included. Best of five alternating one-thread
// runs after warm-up on AMD EPYC 9655. Native 8.627751 s, Python MD.run(frame, 5)
// 7.527081 s, LAMMPS 22 Jul 2025 Update 4 run 5 with zero, nve and qeq/reaxff
// (every step, 0 to 10 Å, tolerance 1e-12, maxiter 500) 23.115301 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/fix_gravity.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.qeq-shielded-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Initial list and shielded charges followed by ballistic water MD",
                  {"water"}})
{
    const int side = s.size(26);
    if (side < 8 || side > 894)
        throw UsageError("Shielded QEq requires 8 to 894 water centers per side");
    cpu::Frame initial(3 * side * side * side);
    initial.box = cpu::Box::cubic(3.1 * side);
    constexpr double dx[] = {0., -.02, -.11};
    constexpr double dy[] = {0., .78, -.74};
    constexpr double dz[] = {0., -.58, -.62};
    for (int i = 0; i < initial.nlocal(); ++i)
    {
        const int c = i / 3;
        const int a = i % 3;
        const int layer = c / side / side;
        const double phi = 2.399963229728653 * c;
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_type)[i] = a == 0 ? 1 : 2;
        initial.span(kAtom_mass)[i] = a == 0 ? 15.999 : 1.008;
        initial.span(kAtom_charge)[i] = 0;
        initial.span(kAtom_x)[i] = 3.1 * (c % side + .5) + std::cos(phi) * dx[a] - std::sin(phi) * dy[a];
        initial.span(kAtom_y)[i] = 3.1 * (c / side % side + .5) + std::sin(phi) * dx[a] + std::cos(phi) * dy[a];
        initial.span(kAtom_z)[i] = 3.1 * (layer + .5) + dz[a];
        initial.span(kAtom_vx)[i] = 3 * std::sin(.7 * i);
        initial.span(kAtom_vy)[i] = 2 * std::cos(.29 * i);
        initial.span(kAtom_vz)[i] = std::sin(.37 * i);
    }
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::QEq model(10.);
    model.set_type(1, 8.5, 17.9978, 1.0503);
    model.set_type(2, 5.32, 14.8732, 1.0206);
    cpu::md::MD sim;
    sim.set_units("metal");
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    sim.set_neighbor(cpu::NeighborList<>{10., 2.});
    sim.set_integrator(cpu::md::VelocityVerlet{.00025});
    sim.set_evaluator(cpu::md::FixGravity{0., 0., 0., 1.});
    sim.set_observer_ref(model);
    sim.build();
    Timer timer(s, sim, frame, s.steps(5));
    timer.set_reset([&] {
        sim.run(restart, 0);
        frame = initial;
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("objective", model.qeq_energy(), "eV");
    s.check_invariant("mean_charge", std::abs(model.net_charge()) / frame.nlocal(), 1e-12, "e", "Neutral system");
}
} // namespace
