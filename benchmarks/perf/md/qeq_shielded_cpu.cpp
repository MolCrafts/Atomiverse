/// @brief Neutral shielded charge equilibration at fixed geometry and during MD.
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

void set_oxygen_hydrogen(cpu::md::QEq& model)
{
    model.set_type(1, 8.5, 17.9978, 1.0503);
    model.set_type(2, 5.32, 14.8732, 1.0206);
}

void check_charges(Session& s, const cpu::md::QEq& model, int atoms)
{
    s.metric("atoms", atoms, "count");
    const double objective = model.qeq_energy();
    s.metric("objective", objective, "eV");
    s.check_invariant("mean_charge", std::abs(model.net_charge()) / atoms, 1e-12, "e", "Neutral system");
    // With unequal electronegativities the minimum lies below the zero-charge trial state.
    s.check_invariant("negative_objective", std::isfinite(objective) && objective < 0 ? 0. : 1., 0., "flag",
                      "Finite energy below that of neutral atoms");
}

// atv_perf run --case md.qeq-shielded-single-cpu --size 37 --threads 1 --warmup 0 --repeats 1
// 50,653 C/H/O atoms, fresh zero charges and list construction in each solve. One warm-up,
// then five alternating trials on AMD EPYC 9655, one active thread each, 1 min load 139–197.
// Best native 1.063422 s, Python atv.Evaluate(units="metal").set_evaluator(model).run(frame)
// (run only) 1.084136 s, LAMMPS 22 Jul 2025 Update 4 run 0 5.512249 s. Charge only,
// pair_style zero 10, zero skin, fix eq all qeq/reaxff 1 0 10 1e-12 params maxiter 500.
ATV_PERF_CASE(s, {"md.qeq-shielded-single-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "One shielded charge solve on a distorted periodic C/H/O lattice",
                  {"cho"}})
{
    const int side = s.size(37);
    if (side < 10 || side > 1290)
        throw UsageError("Shielded QEq requires 10 to 1290 sites per side");
    cpu::Frame frame(side * side * side);
    constexpr double spacing = 2.2;
    frame.box = cpu::Box::cubic(spacing * side);
    constexpr double mass[] = {15.999, 1.008, 12.011};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int layer = i / side / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 1 + i % 3;
        frame.span(kAtom_mass)[i] = mass[i % 3];
        frame.span(kAtom_charge)[i] = 0;
        frame.span(kAtom_x)[i] = spacing * (i % side + .5) + .18 * std::sin(.7 * i);
        frame.span(kAtom_y)[i] = spacing * (i / side % side + .5) + .18 * std::cos(.29 * i);
        frame.span(kAtom_z)[i] = spacing * (layer + .5) + .18 * std::sin(.37 * i);
    }

    cpu::md::QEq model(10.);
    set_oxygen_hydrogen(model);
    model.set_type(3, 5.343, 11.741, .9);
    auto solve = [&] { model.run(frame, "metal"); };
    s.warmup(solve);
    s.measure(1, "call", solve);
    check_charges(s, model, frame.nlocal());
}

// atv_perf run --case md.qeq-shielded-cpu --size 26 --steps 5 --threads 1 --warmup 0 --repeats 1
// 52,728 atoms, fresh inputs, setup included. Best of five alternating one-thread
// runs after warm-up on AMD EPYC 9655, 1 min load 87–234. Native 4.485107 s, Python MD.run(frame, 5)
// 4.259390 s, LAMMPS 22 Jul 2025 Update 4 run 5 with zero, nve and qeq/reaxff
// (every step, 0 to 10 Å, tolerance 1e-12, maxiter 500) 24.450489 s.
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
    set_oxygen_hydrogen(model);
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
    check_charges(s, model, frame.nlocal());
}
} // namespace
