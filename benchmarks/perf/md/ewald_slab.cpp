/// @brief Direct Ewald on a jittered 50 × 50 × 20 film of alternating ions.
/// atv_perf run --case md.ewald-slab-cpu --threads 1 --warmup 0 --repeats 1
/// AMD EPYC 9655, 50,000 ions, one thread, one warm-up then best of five
/// alternating calls: native 6.92239 s, Python Evaluate.run 5.97690 s, reference 46.6611 s.
/// LAMMPS 2025.7.22.4.0 run 0, coul/long 10, table 0, gewald 0.3,
/// kmax/ewald 44 44 66, slab 3, p p f, half list and skin 0.5.
#include "../core/timer.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.ewald-slab-cpu", Backend::cpu, Scope::warm_e2e, "Direct slab Ewald energy and forces", {"film"}})
{
    constexpr int n = 50000;
    constexpr double alpha = .3;
    const double spacing = std::cbrt(1. / .04);
    const double length = 50 * spacing;
    const double radius = std::numbers::pi * 44 / (alpha * length);
    const double accuracy = std::exp(-1.00001 * radius * radius);
    cpu::Frame frame(n);
    frame.box = cpu::Box(cpu::Box::orthorhombic(length, length, length / 2).cell(), {true, true, false});
    std::uint32_t state = 12345;
    for (int i = 0; i < n; ++i)
    {
        int slot = i;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            state = 1664525U * state + 1013904223U;
            frame.span(key)[i] = (slot % 50 + .2 + .6 * state / 4294967296.) * spacing;
            slot /= 50;
        }
        frame.span(kAtom_z)[i] += 2.5 * spacing;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_charge)[i] = 1 - 2 * (i % 2);
    }
    cpu::NeighborList<> list{10., .5};
    list.set_atom_sort(1, std::nullopt, false);
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor_ref(list);
    eval.set_evaluator(cpu::CoulLong{alpha, 10.});
    cpu::KSpaceEwald reciprocal{alpha, accuracy};
    reciprocal.set_slab_factor(3.);
    eval.set_evaluator(std::move(reciprocal));
    eval.build();
    Timer timer(s, eval, frame, 1);
    timer.warmup();
    timer.measure();
    s.metric("ions", n, "atoms");
    s.metric("half_list", list.pairs().total_pairs, "pairs");
    longrange::EwaldSum modes(alpha, accuracy);
    modes.rebuild(cpu::Box::orthorhombic(length, length, 1.5 * length).inv_cell());
    s.metric("modes", static_cast<double>(modes.size()), "vectors");
    s.metric("energy", frame.meta.get(kEnergy), "eV");
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const AccReal* force = frame.span(key);
        s.check_invariant(std::string(key.key), std::accumulate(force, force + n, 0.), 1e-8, "eV/Angstrom",
                          "Uniform translation leaves the slab energy unchanged");
    }
}
} // namespace
