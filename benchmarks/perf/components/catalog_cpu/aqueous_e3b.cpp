/// @brief Water lattice for three-body and reduced-site interactions.
#include "../case_cpu.h"
#include "atomiverse/cpu/potentials/pair_e3b.h"
#ifdef ATV_HAS_EVALUATE
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/potentials/pair_buffered_147.h"
#endif
#include <cmath>
#include <numbers>

namespace atv_perf::component
{
namespace
{
// Zero-based contiguous O,H,H tags. Vary the orientation and offset to
// sample the switch without placing oxygen pairs on the sharp cutoff.
cpu::Frame water_lattice(int side)
{
    if (side < 5 || side > 894)
        throw UsageError("water needs --size in [5, 894]");
    constexpr double spacing = 3.104;
    const int count = side * side * side;
    cpu::Frame frame(3 * count);
    frame.box = cpu::Box::cubic(side * spacing);
    for (int i = 0; i < count; ++i)
    {
        const double angle = 2.4 * i;
        const double x = (i % side + .5) * spacing + .05 * std::sin(angle);
        const double y = (i / side % side + .5) * spacing + .05 * std::cos(angle);
        const int layer = i / side / side;
        const double z = (layer + .5) * spacing;
        for (int h = 0; h < 3; ++h)
        {
            const int row = 3 * i + h;
            const double length = h == 0 ? 0 : .9572;
            const double theta = angle + (h == 2 ? 104.52 * std::numbers::pi / 180 : 0);
            frame.span(kAtom_tag)[row] = row;
            frame.span(kAtom_type)[row] = h == 0 ? 1 : 2;
            frame.span(kAtom_mass)[row] = h == 0 ? 15.9994 : 1.008;
            frame.span(kAtom_x)[row] = x + length * std::cos(theta);
            frame.span(kAtom_y)[row] = y + length * std::sin(theta);
            frame.span(kAtom_z)[row] = z;
            frame.span(kAtom_vx)[row] = frame.span(kAtom_vy)[row] = frame.span(kAtom_vz)[row] = 0;
        }
    }
    frame.rebuild_tag_index(0, frame.nlocal());
    return frame;
}
constexpr Workload kWater{water_lattice, 25, 10, 1e-5};
} // namespace
} // namespace atv_perf::component

namespace
{
// AMD EPYC 9655, one thread each on the same core, b64ea95eb and LAMMPS 2025-07-22 update 4, E3B 2015.
// atv_perf run --case component.pair.e3b-cpu --threads 1 --steps 10 --repeats 5
// 46,875 atoms, five alternating batches, component 0.317224 s vs run 10 Pair 0.380470 s (1.20x faster than LAMMPS).
// Python Evaluate.run vs run 0 post no, 48,330 atoms, 3x3x2 OpenMM 8.6.1 TIP3P boxes at 0.997 g/cm³,
// skin 1.2 Å, best of five alternating calls 0.086470 s vs 0.151616 s (1.75x faster than LAMMPS).
ATV_COMPONENT("pair.e3b", kWater,
              backend::PairE3B{1, 2, 150 / 4.184, -1005 / 4.184, 1880 / 4.184, 453000 / 4.184, 1.907, 4.872, 5., 5.2,
                               5.2, .966772});

#ifdef ATV_HAS_EVALUATE
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::component;

// atv_perf run --case component.pair.buffered-147-cpu --size 26 --threads 1 --warmup 1 --repeats 1 --json -
// Compare one real-unit Evaluate pass with run 0 pre yes post no, pair_style amoeba include hal,
// zero bonded energies, pair pressure, identical 3.104 A water lattice and 2 A skin.
// AMD EPYC 9655, 52,728 atoms, one busy thread each, best of five alternating calls against
// LAMMPS 22 Jul 2025 update 4. Native 0.191629 s vs 0.344696 s (1.80x faster than LAMMPS).
ATV_PERF_CASE(s, {"component.pair.buffered-147-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Buffered 14-7 on reduced water sites",
                  {"default"}})
{
    const int side = s.size(26);
    auto frame = water_lattice(side);
    for (int i = 0; i < frame.nlocal(); i += 3)
    {
        frame.add_bond(i, i + 1, 1);
        frame.add_bond(i, i + 2, 1);
    }
    frame.build_special_list();
    cpu::PairBuffered147 pair{{{1, {3.405, .110}}, {2, {2.655, .0135, .91}}}, 9, 1.2};
    cpu::Evaluate eval;
    eval.set_units("real");
    eval.set_neighbor(cpu::NeighborList<>{pair.neighbor_cutoff(), 2.0});
    eval.set_evaluator_ref(pair);
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("atoms", frame.nlocal(), "count");
    const double energy = frame.meta.get(kEnergy);
    s.metric("potential", energy, "kcal/mol");
    s.check_invariant("pair energy", energy - frame.meta.get(kEnergyPair), 0, "kcal/mol",
                      "Only pair forces are active");
    if (side == 26)
    {
        s.check_oracle("energy", energy, 17044.01582793796, 0, 1e-8, "kcal/mol",
                       "LAMMPS 22 Jul 2025 update 4, thermo pe");
    }
}
#endif
} // namespace
