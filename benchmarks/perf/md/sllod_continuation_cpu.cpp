/// @brief Two blocks of shear with a pending flip at the boundary.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.sllod-continuation-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Continued SLLOD shear of a Lennard-Jones liquid",
                  {"lj"}})
{
    const BigInt steps = s.steps(100);
    if (steps < 2)
        throw UsageError("choose at least two steps for a continuation");
    constexpr double dt = .002;
    constexpr double rate = .01;
    const BigInt first = steps / 2;
    const double strain = .5 - (static_cast<double>(first) - .5) * rate * dt;
    auto initial = component::liquid(s.size(36));
    auto cell = initial.box.cell();
    const double edge = cell(0, 0);
    cell(0, 1) = strain * edge;
    initial.box.set_cell(cell);
    for (int i = 0; i < initial.nlocal(); ++i)
        initial.span(kAtom_x)[i] += strain * initial.span(kAtom_y)[i];

    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::NeighborList<>{2.5, .3});
    sim.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    sim.set_integrator(cpu::md::NvtSllod{1, .1, dt, rate, md::kFlowXY, 3});
    sim.build();
    s.set_timed("driver", sim.plan().node_name(), "");
    Measurement sample;
    sample.units = static_cast<double>(steps);
    sample.unit = "step";
    sample.reset = [&] {
        sim.run(restart, 0);
        frame = initial;
    };
    double pending = 0;
    sample.run = [&] {
        advance(sim, frame, first);
        pending = frame.box.cell()(0, 1) / edge;
        advance(sim, frame, steps - first);
    };
    s.warmup([&] {
        sample.reset();
        sample.run();
    });
    s.measure(sample);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("final_energy", frame.meta.get(kEnergy), "lj");
    s.check_invariant("pending", pending - (.5 + .5 * rate * dt), 1e-12, "lj", "Flip waits until the next drift");
    s.check_invariant("strain", frame.box.cell()(0, 1) / edge - (strain + static_cast<double>(steps) * rate * dt - 1),
                      1e-12, "lj", "One lattice period removed during the second block");
}
} // namespace
} // namespace atv_perf
