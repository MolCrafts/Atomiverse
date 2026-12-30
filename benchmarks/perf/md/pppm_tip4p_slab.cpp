// atv_perf run --case md.pppm-tip4p-slab-cpu --threads 1 --warmup 1 --repeats 1
// 32 x 32 x 16 waters at 3.104 spacing, lj units, periodic xy, open z.
// Match lj/cut/tip4p/long with table 0 shift yes and pppm/tip4p slab 3,
// skin 1 and run 0 pre yes post no. Best of five alternating samples,
// 49,152 atoms on one AMD EPYC 9655 thread. Native Evaluate 0.419358 s,
// Python Evaluate.run 0.502530 s, LAMMPS 22 Jul 2025 Update 4 1.11363 s.

#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_long.h"
#include <cmath>
#include <numbers>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(
    s, {"md.pppm-tip4p-slab-cpu", Backend::cpu, Scope::warm_e2e, "Neutral water film with padded ik mesh", {"film"}})
{
    constexpr int side = 32;
    constexpr int waters = side * side * 16;
    constexpr int n = 3 * waters;
    constexpr double spacing = 3.104;
    constexpr double length = side * spacing;
    constexpr double angle = 104.52 * std::numbers::pi / 180;
    const double along = .9572 * std::cos(angle / 2);
    const double across = .9572 * std::sin(angle / 2);
    cpu::Frame frame(n);
    frame.box = cpu::Box(Mat3::diagonal(length, length, 64), {true, true, false});
    double dipole = 0;
    for (int j = 0; j < waters; ++j)
    {
        const double x = (j % side + .5) * spacing + .07 * std::sin(.61 * j);
        const double y = (j / side % side + .5) * spacing + .07 * std::cos(.73 * j);
        const int layer = j / (side * side);
        const double z = 32 + (layer - 7.5) * spacing + .09 * std::sin(.37 * j);
        const double tilt = .19 + .92 * std::sin(1.37 * j);
        const double azimuth = 2.4 * j;
        const double c = std::cos(azimuth);
        const double sn = std::sin(azimuth);
        dipole += 1.04 * (along - .15) * std::sin(tilt);
        for (int k = 0; k < 3; ++k)
        {
            const int i = 3 * j + k;
            const double radial = k == 0 ? 0 : along * std::cos(tilt);
            const double lateral = k == 0 ? 0 : (k == 1 ? -across : across);
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = k == 0 ? 1 : 2;
            frame.span(kAtom_mass)[i] = k == 0 ? 15.9994 : 1.008;
            frame.span(kAtom_charge)[i] = k == 0 ? -1.04 : .52;
            frame.span(kAtom_x)[i] = x + radial * c - lateral * sn;
            frame.span(kAtom_y)[i] = y + radial * sn + lateral * c;
            frame.span(kAtom_z)[i] = z + (k == 0 ? 0 : along * std::sin(tilt));
        }
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 1; i <= n; i += 3)
    {
        frame.add_bond(i, i + 1, 0);
        frame.add_bond(i, i + 2, 0);
    }
    frame.build_special_list();
    cpu::PairLJCutTip4pLong pair{1, 2, .15, .9572, angle, .000466, 3.15365, 9, 10, .4, true, {0, 0, 0}, {0, 0, 0}};
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::NeighborList<>{pair.neighbor_cutoff(), 1.});
    eval.set_evaluator_ref(pair);
    eval.set_evaluator(cpu::KSpacePPPM{pair, {100, 100, 192}, 5, 3.});
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", n, "atoms");
    s.metric("dipole_z", dipole, "lj");
    s.metric("potential", frame.meta.get(kEnergy), "lj");
    s.check_invariant("polarized", std::abs(dipole) > 1 ? 0 : 1, 0, "flag", "The film has a normal dipole");
    s.check_invariant("energy", std::isfinite(frame.meta.get(kEnergy)) ? 0 : 1, 0, "flag", "Finite corrected energy");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += frame.span(key)[i];
        s.check_invariant(key.key, sum, 1e-8, "lj", "Finite forces with zero resultant");
    }
}
} // namespace
