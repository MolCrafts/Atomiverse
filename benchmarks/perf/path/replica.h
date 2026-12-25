#pragma once
#include "../harness/perf.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include <limits>

namespace {
using namespace ATV;
using namespace atv_perf;

// Five images of a periodic dimer lattice at 2/64 atoms per cubic angstrom.
// The stretched initial endpoint wins collapse, so repeated runs start alike.
template <class InteriorStep, class Driver>
void measure_band(Session& s, Driver& driver) {
    const int side = s.size(29);
    const auto budget = s.steps(32);
    if (side < 1 || side > 1023 || budget < 1
        || budget > std::numeric_limits<int>::max())
        throw UsageError(
            "Use a side in [1,1023] and a positive int evaluation budget");
    const int bonds = side * side * side;
    const int n = 2 * bonds;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(4. * side);
    for (int i = 0; i < n; ++i) {
        const int j = i / 2;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 16;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = 1 + 4 * (j % side) + 1.5 * (i % 2);
        f.span(kAtom_y)[i] = 2 + 4 * (j / side % side);
        f.span(kAtom_z)[i] = 2 + 4 * (j / side / side);
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        f.add_bond(i, i + 1, 0);
    auto end = f;
    for (int i = 1; i < n; i += 2)
        end.span(kAtom_x)[i] -= .5;
    cpu::LinearInterpolation expansion(std::move(end), 5);
    driver.set_units("metal");
    driver.on(path::Phase::search_direction)
        .add(InteriorStep{n, static_cast<int>(budget)}, 0);
    s.instrument(driver);
    driver.build();
    int completed = 0;
    auto run = [&] {
        completed = driver.run(f, expansion, static_cast<int>(budget));
    };
    s.warmup(run);
    s.measure(budget, "evaluation", run);
    s.attach(driver);
    s.metric("atoms", n, "count");
    s.metric("bonds", bonds, "count");
    s.metric("images", expansion.n_replicas(), "count");
    s.metric("evaluations", completed, "count");
    s.check_invariant("budget", completed - budget, 0, "count",
                      "Fixed band budget");
    s.check_invariant("energy", f.meta.get(kEnergy) - .125 * bonds,
                      1e-9 * bonds, "eV",
                      "Stretched endpoint has K=0.5 and displacement 0.5");
}
} // namespace
