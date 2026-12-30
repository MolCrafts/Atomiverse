/// @brief Periodic distance windows in reduced units, with no nonbonded term.
#include "../core/timer.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"

#include <cmath>
#include <memory>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case sampling.flat-bottom-bias-cpu --size 36 --steps 100 --threads 1 --warmup 1 --repeats 5
// 46,656 atoms, 23,328 windows, density 0.8, dt=0.001. AMD EPYC 9655, one thread each.
// Best of five alternating warm 100-step samples (one repeat per invocation), revision 0b6e6236e.
// Native 0.064663 s, Python MD.run 0.075418 s, OpenMM 8.6.1.dev-b399af4 CPU 0.144701 s
// with one periodic CustomBondForce (k and both bounds per bond) and Verlet velocities shifted back by half a kick.
ATV_PERF_CASE(s, {"sampling.flat-bottom-bias-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Velocity Verlet with disjoint periodic flat-bottom distance restraints",
                  {"distance"}})
{
    const int side = s.size(36);
    if (side < 4 || side > 1290 || side % 2 != 0)
        throw UsageError("Use an even lattice side between 4 and 1290");
    const int n = side * side * side;
    const int pairs = n / 2;
    const double spacing = std::cbrt(1.0 / 0.8);
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        const int layer = i / side / side;
        frame.span(kAtom_x)[i] = (layer + 0.5) * spacing;
        frame.span(kAtom_y)[i] = (i / side % side + 0.5) * spacing;
        frame.span(kAtom_z)[i] = (i % side + 0.5) * spacing;
    }
    frame.rebuild_tag_index(0, n);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_integrator(cpu::md::VelocityVerlet{0.001});
    // Initially at rest, with equal violations on opposite sides and every third pair free.
    std::vector<std::shared_ptr<cpu::bias::HarmonicBias>> windows;
    windows.reserve(pairs);
    for (int i = 0; i < pairs; ++i)
    {
        const double lower = spacing + 0.1 - 0.2 * (i % 3);
        windows.push_back(std::make_shared<cpu::bias::HarmonicBias>(
            std::make_unique<cpu::bias::DistanceCV>(2 * i + 1, 2 * i + 2), 2, lower, lower + 0.2));
    }
    sim.set_evaluator(cpu::bias::HarmonicWindows{std::move(windows)});
    sim.build();
    sim.run(frame, 0);
    const int active = pairs - (pairs + 1) / 3;
    s.check_invariant("initial-energy", frame.meta.get(kEnergy) / active - 0.01, 1e-10, "lj",
                      "Each active window starts 0.1 beyond its bound at k=2");
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "count");
    s.metric("windows", pairs, "count");
    double imbalance = 0;
    const auto force = frame.span(kAtom_fz);
    for (int i = 0; i < n; i += 2)
        imbalance += std::abs(force[i] + force[i + 1]);
    s.check_invariant("pair-balance", imbalance, 1e-10, "lj", "Opposite forces on each tagged pair");
}
} // namespace
