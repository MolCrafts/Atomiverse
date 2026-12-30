#include "../core/perf.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case sampling.remd-cpu --variant composite --size 50 --steps 50 --threads 1 --warmup 1 --repeats 5
// Four replicas of 50,000 atoms and 25,000 dimers each, density 0.8 in LJ units.
// AMD EPYC 9655, one thread, 50 rounds of five MD steps. Best of five after one warm-up was 8.061 s.
// Python Remd.set_evaluator (both terms), set_neighbor and run(frame, 50) took 7.777 s, best of three after warm-up.
// Sugita–Okamoto (1999) and the radial potentials provide a closed form without a reference time.
ATV_PERF_CASE(s,
              {"sampling.remd-cpu", Backend::cpu, Scope::warm_e2e, "Temperature exchange of LJ dimers", {"composite"}})
{
    const int nx = s.size(50);
    const BigInt rounds = s.steps(50);
    if (nx < 10 || nx > 1500 || nx % 2 != 0 || rounds < 1)
        throw UsageError("Use an even side in [10,1500] and positive exchange rounds");
    const int ny = 4 * nx / 5;
    const int nz = nx / 2;
    const int n = nx * ny * nz;
    const double a = std::cbrt(1. / .8);
    cpu::Frame initial(n);
    initial.box = cpu::Box::orthorhombic(nx * a, ny * a, nz * a);
    for (int i = 0; i < n; ++i)
    {
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_type)[i] = 0;
        initial.span(kAtom_x)[i] = a * (.5 + i % nx);
        initial.span(kAtom_y)[i] = a * (.5 + i / nx % ny);
        const int layer = i / nx / ny;
        initial.span(kAtom_z)[i] = a * (.5 + layer);
    }
    initial.clear_tag_index();
    initial.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        initial.add_bond(i + 1, i + 2, 0);
    initial.build_special_list();
    BigInt attempts = 0;
    double energy = 0;
    auto run = [&] {
        auto frame = initial;
        cpu::path::Remd driver({1., 1.05, 1.10, 1.15}, .002, 5, 7);
        driver.set_thermostat_tau(.1);
        driver.set_program_builder(
            [](cpu::md::MD& md, double, void* user) {
                md.set_threads(static_cast<Session*>(user)->threads());
                cpu::PairLJCut pair(1., 1., 2.5);
                pair.set_special_bonds(.5, 1., 1.);
                md.set_neighbor(cpu::NeighborList<>{2.5, .3});
                md.set_evaluator(std::move(pair));
                md.set_evaluator(cpu::BondHarmonic{{2.5}, {1.}});
            },
            &s);
        driver.run(frame, rounds);
        attempts = driver.exchange_attempts();
        energy = frame.meta.get(kEnergy);
    };
    s.warmup(run);
    s.measure(rounds, "round", run);
    s.metric("atoms_per_replica", n, "count");
    s.metric("cold_energy", energy, "lj");
    const BigInt expected = rounds + (rounds + 1) / 2;
    s.check_oracle("attempts", attempts, expected, 0, 0, "count", "Two even edges and one odd edge");
}
} // namespace
