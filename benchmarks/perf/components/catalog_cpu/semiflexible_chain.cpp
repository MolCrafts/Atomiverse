/// @brief Meltable chain bending across periodic faces.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/angle_mwlc.h"

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::component;

// atv_perf run --case component.angle.mwlc-cpu --size 36 --steps 200 --threads 1 --warmup 1 --repeats 1 --json -
// 46,656 atoms at density 0.8, 23,328 alternating angles, periodic chains. LJ cutoff 2.5, skin 0.3.
// Five alternating trials on AMD EPYC 9655, one thread each. Best component time 0.245272 s
// vs LAMMPS 22 Jul 2025 Update 4 Bond 0.31849 s (mwlc only, thermo 1, dt 1e-5, run 200 twice).
// Same melt and CPU, one shared core, best of five alternating warmed calls including neighbor setup.
// Python Evaluate.run(frame) with shifted LJ and MWLC took 25.24 ms vs 28.34 ms for the same LAMMPS run 0.
ATV_PERF_CASE(s, {"component.angle.mwlc-cpu", Backend::cpu, Scope::kernel, "Meltable chain bending", {"default"}})
{
    const auto mixed = [](int side) {
        auto frame = chains(side);
        // Translate by half a lattice spacing so chains straddle all three periodic faces.
        const double shift = 0.5 * frame.box.lengths()[0] / side;
        int axis = 0;
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (auto& q : values(frame, key))
                q = frame.box.wrap_axis(q - shift, axis);
            ++axis;
        }
        const auto count = frame.span(kAtom_num_angle);
        auto types = frame.span(kAtom_angle_type);
        int index = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (int j = 0; j < count[i]; ++j)
                types(i, j) = index++ % 2;
        }
        return frame;
    };
    const auto bend = [] { return cpu::AngleWormLikeChain{{5., 2.7}, {0.8, 1.3}, {4.2, 0.6}, {1., 1.7}}; };
    check_gradient<Cpu>(s, {mixed, 36, 200, kChains.dt}, bend);

    auto frame = mixed(s.size(36));
    auto angle = bend();
    Cpu::PairLJCut pair(1., 1., kLjCutoff);
    pair.set_special_bonds(1., 1., 1.);
    Cpu::MD md;
    md.set_units("lj");
    md.set_neighbor(Cpu::NeighborList{kLjCutoff, kSkin});
    md.set_evaluator_ref(pair);
    md.set_evaluator_ref(angle);
    md.set_integrator(Cpu::VelocityVerlet{kChains.dt});
    Timer timer(s, md, angle, frame, s.steps(200));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("angle_energy", frame.meta.get(kEnergyAngle), "eps");
    s.check_invariant("nonfinite", count_nonfinite(frame), 0, "count", "finite positions and velocities");
}
} // namespace
