/// @brief Two oppositely charged square lattices evaluated on a warm process.
#include "atomiverse/cpu/potentials/ewald_2d.h"
#include "../harness/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"md.ewald-2d-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Open-z point-charge slab through Evaluate",
                  {"planes"}}) {
    constexpr int side = 8, layer = side * side, n = 2 * layer;
    constexpr double alpha = .8, cutoff = 7.5, accuracy = 1e-16;
    cpu::Frame frame(n);
    frame.box = cpu::Box::orthorhombic(16, 16, 20);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_charge)[i] = i < layer ? 1 : -1;
        frame.span(kAtom_x)[i] = 1 + 2 * (i % side);
        frame.span(kAtom_y)[i] = 1 + 2 * ((i / side) % side);
        frame.span(kAtom_z)[i] = i < layer ? 8 : 12;
    }
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::md::NeighborList<>{cutoff, .25});
    eval.set_evaluator(cpu::Ewald2D{alpha, cutoff, accuracy});
    eval.build();
    auto evaluate = [&] { eval.run(frame); };
    s.warmup(evaluate);
    s.measure(1, "call", evaluate);
    const longrange::SlabQuadrature grid(16, 16, 4, alpha, accuracy);
    s.metric("ions", n, "atoms");
    s.metric("planar_modes", grid.modes.size(), "modes");
    s.metric("normal_nodes", grid.nodes.size(), "nodes");
    const auto& w = frame.meta.get(kStress);
    s.check_invariant(
        "virial_trace", (w[0] + w[1] + w[2] - frame.meta.get(kEnergy)) / n,
        1e-9, "lj/atom", "Coulomb homogeneity at fixed fractional coordinates");
}
} // namespace
