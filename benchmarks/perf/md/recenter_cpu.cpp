/// @brief Recenter a liquid on the initial center of alternate atoms.
/// atv_perf run --case md.recenter-cpu --size 37 --steps 100 --threads 1 --warmup 1 --repeats 5
/// Public Python runs used the same exported 50,653 atoms, 100 warm-up and 100 timed steps,
/// with common reduced units (Å, amu, eV) for a 1 fs step and energy and virial every step.
/// AMD EPYC 9655, one thread, best of five alternating runs: Atomiverse 0.540680 s,
/// LAMMPS 22 Jul 2025 Update 4 (nve, recenter INIT INIT INIT shift all) 1.741877 s.
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/fix_recenter.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "lj_liquid.h"
#include <iomanip>

namespace
{
using namespace ATV;
using namespace atv_perf;
ATV_PERF_CASE(s, {"md.recenter-cpu", Backend::cpu, Scope::steady_loop, "Shift an LJ liquid after drift", {"lj"}})
{
    const int side = s.size(37);
    if (side < 6 || side > 1290)
        throw UsageError("Recenter needs a side in [6,1290]");
    auto frame = liquid::make_liquid(side, 0.0177, false);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    auto mask = frame.span(cpu::kAtomGroupMask);
    for (int i = 0; i < frame.nlocal(); ++i)
        mask[i] = 2 + i % 2;
    s.artifact("initial.csv", [&](std::ostream& out) {
        out << std::setprecision(17) << "x,y,z,vx,vy,vz\n";
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz})
                out << frame.span(key)[i] << (std::string_view(key.key) == kAtom_vz.key ? '\n' : ',');
        }
    });
    using Fix = cpu::md::FixRecenter;
    constexpr auto init = Fix::Axis::initial;
    Fix fix({init, init, init}, 1, 2);
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::NeighborList<>{liquid::kCutoff, 1.0});
    sim.set_integrator(cpu::md::VelocityVerlet{0.001});
    sim.set_evaluator(cpu::PairLJCut{liquid::kEps, liquid::kSigma, liquid::kCutoff});
    sim.set_observer_ref(fix);
    sim.build();
    sim.run(frame, 0);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("distance", fix.distance(), "angstrom");
}
} // namespace
