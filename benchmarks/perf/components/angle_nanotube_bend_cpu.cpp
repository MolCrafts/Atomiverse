/// @brief Mixed elastic and buckled nanotube bends on a frozen periodic melt.
// atv_perf run --case component.angle.nanotube-bend-cpu --size 36 --threads 1 --steps 200 --warmup 1 --repeats 1
// Best of five alternating samples on one AMD EPYC 9655 thread, 46,656 sites, 23,328 bends.
// Global energy and virial, 200 launches took 0.151923 s vs 0.225426 s for
// LAMMPS 22 Jul 2025 Update 4 AngleMesoCNT::compute(1, 1). With unshifted LJ
// and intrachain exclusions, five Python Evaluate.run calls took 0.118046 s
// vs 0.206401 s for five run 0 pre yes post no calls on the same snapshot.
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_nanotube_bend.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <cmath>
#include <tuple>
#include <utility>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"component.angle.nanotube-bend-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Carbon nanotube bending and buckling in four-site chains",
                  {"liquid"}})
{
    const int side = s.size(36);
    if (side < 8 || side % 4 || side > 1288)
        throw UsageError("Nanotube bending needs a multiple of four in [8,1288]");
    const int n = side * side * side;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(16. * side);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 3000;
        frame.span(kAtom_x)[i] = 8 + 16 * (i % side) + .03 * (i % 7);
        frame.span(kAtom_y)[i] = 8 + 16 * (i / side % side) + .17 * ((i % 7) * (i % 7) % 7);
        const int layer = i / side / side;
        frame.span(kAtom_z)[i] = 8 + 16 * layer + .13 * (3 * (i % 11) % 11);
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % 4 != 3)
            frame.add_bond(i, i + 1, 0);
        if (i % 4 < 2)
            frame.add_angle(i, i + 1, i + 2, i % 2);
    }
    frame.build_special_list();
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::NeighborList<>{37., 4.});
    cpu::PairLJCut lj(.06, 14.85, 37.);
    lj.set_energy_shift(false);
    lj.set_special_bonds(0, 0, 0);
    eval.set_evaluator(std::move(lj));
    constexpr auto mode = cpu::AngleNanotubeBend::Mode::buckling;
    cpu::AngleNanotubeBend angle({std::tuple{10, 10, 14., mode}, std::tuple{13, 4, 18., mode}});
    eval.set_evaluator_ref(angle);
    eval.build();
    Timer timer(s, eval, angle, frame, s.steps(200));
    timer.warmup();
    timer.measure();
    const double energy = frame.meta.get(kEnergyAngle);
    s.metric("atoms", n, "atoms");
    s.metric("angle", energy, "eV");
    s.check_invariant("bending", energy > 0 && std::isfinite(energy) ? 0 : 1, 0, "count",
                      "Positive finite bending energy");
    if (side == 36)
    {
        s.check_oracle(
            "angle_energy", energy, 43708.21620931954, 0., 1.e-8, "eV",
            "LAMMPS 22 Jul 2025 Update 4, metal, angle_style mesocnt, run 0 eangle, 14238 of 23328 bends buckled");
    }
}
} // namespace
