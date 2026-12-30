#include "../core/perf.h"
#include "atomiverse/cpu/path/hremd.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Three replicas at liquid argon density with disjoint type-1 bonds along z.
// Same lattice and +/-0.2 angstrom jitter as argon(side), using the standard C++ generator.
template <class Ladder>
void measure_snapshots(Session& s, Ladder& ladder)
{
    const int side = s.size(37);
    const auto reads = s.steps(48);
    if (side < 5 || side > 1024 || reads < 1)
        throw UsageError("Use a side in [5,1024] and a positive number of reads");
    const int n = side * side * side;
    cpu::Frame frame(n);
    const double spacing = std::pow(0.02071, -1. / 3);
    frame.box = cpu::Box::cubic(side * spacing);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> jitter(-.2, .2);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 39.948;
        frame.span(kAtom_type)[i] = 0;
        const int layer = i / side / side;
        frame.span(kAtom_x)[i] = spacing * (.5 + layer) + jitter(rng);
        frame.span(kAtom_y)[i] = spacing * (.5 + i / side % side) + jitter(rng);
        frame.span(kAtom_z)[i] = spacing * (.5 + i % side) + jitter(rng);
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int row = 0; row < n; row += side)
    {
        for (int j = 0; j + 1 < side; j += 2)
            frame.add_bond(row + j + 1, row + j + 2, 1);
    }
    frame.build_special_list();
    ladder.set_units("metal");
    ladder.set_thermostat_tau(.1);
    ladder.run(frame, 6);
    auto read = [&] {
        for (BigInt i = 0; i < reads; ++i)
        {
            const auto& labels = ladder.assignment();
            const std::array slots{ladder.replica(0), ladder.replica(1), ladder.replica(2)};
            if (labels.size() != slots.size() || slots[0].nlocal() != n)
                throw std::runtime_error("Incomplete replica read");
        }
    };
    s.warmup(read);
    s.measure(reads, "read", read);
    s.metric("atoms_per_replica", n, "count");
    const int bonds = (side / 2) * side * side;
    s.metric("bonds_per_replica", bonds, "count");
    auto labels = ladder.assignment();
    std::sort(labels.begin(), labels.end());
    s.check_invariant("permutation", labels == std::vector<int>{0, 1, 2} ? 0 : 1, 0, "count",
                      "Each accepted edge transposes two distinct walkers");
    s.check_oracle("attempts", ladder.exchange_attempts(), 6, 0, 0, "count", "One edge per three-slot round");
}

// Both ladders: 50,653 atoms and 24,642 bonds per slot on AMD EPYC 9655, one thread, load 107-111.
// Best of five warm batches per complete read after run(frame, 6). Python timed with time.perf_counter
// around assignment and all three replica(i) calls on argon(37). Permutation composition is a closed form.
// atv_perf run --case sampling.remd-slots-cpu --size 37 --steps 48 --threads 1 --warmup 1 --repeats 5
// Temperature ladder: 0.003694 s native, 0.016320 s Python.
ATV_PERF_CASE(s, {"sampling.remd-slots-cpu", Backend::cpu, Scope::warm_e2e, "Temperature ladder snapshots", {"argon"}})
{
    cpu::path::Remd ladder({120., 180., 270.}, .001, 5, 11);
    ladder.set_program_builder(
        [](cpu::md::MD& md, double, void*) { md.set_evaluator(cpu::BondHarmonic{{0., .2}, {0., 3.64}}); });
    measure_snapshots(s, ladder);
}

// atv_perf run --case sampling.hremd-slots-cpu --size 37 --steps 48 --threads 1 --warmup 1 --repeats 5
// Hamiltonian ladder: 0.018110 s native, 0.029053 s Python.
ATV_PERF_CASE(s, {"sampling.hremd-slots-cpu", Backend::cpu, Scope::warm_e2e, "Hamiltonian ladder snapshots", {"argon"}})
{
    cpu::path::HRemd ladder({.2, .6, 1.}, 120., .001, 5, 11);
    ladder.set_evaluator(.0104, 3.4, 8.5, .5, 2.);
    ladder.set_evaluator({0., .2}, {0., 3.64});
    ladder.set_neighbor(8.5, .3);
    measure_snapshots(s, ladder);
}
} // namespace
