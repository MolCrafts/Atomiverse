/// @brief A fresh p-SLLOD trajectory under uniaxial engineering strain.
// atv_perf run --case md.sllod-psllod-cpu --size 36 --steps 100 --threads 1
// component::liquid(36), density .8, shifted LJ 1/1/2.5, skin .3, x erate .01,
// remap v, dt .002, T 1, damping .1, tchain 3. Add .01*(x-L/2) to reference vx.
// AMD EPYC 9655, 46,656 atoms, one thread, best of five alternating runs after warm-up.
// Native 0.656393 s, Python MD.run(frame, 100) 0.653050 s, LAMMPS 2025.7.22.4.0
// run 100 post no 1.626847 s.
#include "../components/host.h"
#include "atomiverse/cpu/dynamics/nvt_sllod.h"

namespace atv_perf
{
namespace
{
using namespace ATV;

ATV_PERF_CASE(s, {"md.sllod-psllod-cpu", Backend::cpu, Scope::warm_e2e, "p-SLLOD extension of an LJ liquid", {"lj"}})
{
    const BigInt steps = s.steps(100);
    const auto initial = component::liquid(s.size(36));
    cpu::Frame frame(initial);
    cpu::Frame restart(initial);
    cpu::md::MD sim;
    sim.set_units("lj");
    sim.set_neighbor(cpu::NeighborList<>{2.5, .3});
    sim.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    sim.set_integrator(cpu::md::NvtSllod{1, .1, .002, .01, md::kFlowX, 3, true});
    sim.build();
    Timer timer(s, sim, frame, steps);
    timer.set_reset([&] {
        sim.run(restart, 0);
        frame = initial;
    });
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("final_energy", frame.meta.get(kEnergy), "lj");
    const double strain = frame.box.cell()(0, 0) / initial.box.cell()(0, 0) - 1;
    s.check_invariant("strain", strain - 2e-5 * static_cast<double>(steps), 1e-12, "lj", "Constant engineering rate");
}
} // namespace
} // namespace atv_perf
