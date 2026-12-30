#pragma once
#include "../core/timer.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>
#include <numbers>
#include <random>
#include <utility>

namespace atv_perf
{
/// Prepare a periodic melt of chains with harmonic bonds. Activate the
/// supplied topology only after equilibration by mounting its evaluator.
template <class AddTerm>
ATV::cpu::Frame bead_melt(Session& s, ATV::cpu::Evaluate& eval, AddTerm add_term)
{
    using namespace ATV;
    const int side = s.size(37);
    if (side < 8 || side > 1290)
        throw UsageError("choose a lattice side in [8,1290]");
    const int n = side * side * side;
    const double edge = std::cbrt(n / 0.8);
    const double spacing = edge / side;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(edge);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> velocity(0, std::numbers::sqrt2);
    for (int i = 0; i < n; ++i)
    {
        const int chain = i / side;
        const int layer = chain / side;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = ((i % side + chain) % side + .5) * spacing;
        frame.span(kAtom_y)[i] = (chain % side + .5) * spacing;
        frame.span(kAtom_z)[i] = (layer + .5) * spacing;
        frame.span(kAtom_vx)[i] = velocity(rng);
        frame.span(kAtom_vy)[i] = velocity(rng);
        frame.span(kAtom_vz)[i] = velocity(rng);
    }
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < n; ++i)
    {
        if (i % side + 1 < side)
            frame.add_bond(i + 1, i + 2, 1);
        add_term(frame, i, side);
    }

    const auto attach = [spacing](auto& driver) {
        driver.set_units("lj");
        driver.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
        cpu::PairLJCut pair(1, 1, 2.5);
        pair.set_energy_shift(false);
        driver.set_evaluator(std::move(pair));
        driver.set_evaluator(cpu::BondHarmonic{{0, 30}, {0, spacing}});
    };
    cpu::md::MD melt;
    attach(melt);
    melt.set_integrator(cpu::md::VelocityVerlet{0.002});
    melt.build();
    atv_perf::advance(melt, frame, 100);
    attach(eval);
    return frame;
}
} // namespace atv_perf
