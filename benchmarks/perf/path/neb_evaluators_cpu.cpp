#include "../minimize/cell_lj.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/image_forces.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <limits>

namespace
{
using namespace ATV;
using namespace atv_perf;
using namespace atv_perf::minimize;

// atv_perf run --case path.neb-evaluators-cpu --size 23 --threads 1 --warmup 1 --repeats 5
// FCC at unit reduced density, one nearest-neighbor vacancy hop.
// AMD EPYC 9655, 1 busy thread, load average 129–159, 48,667 atoms per image.
// Python NEB.set_evaluator, set_neighbor and run(start, 20), 11 images, 20 updates.
// Best of three alternating warmed calls: 2.6854 s before endpoint reuse, 2.4988 s after.
// The barrier and projected-force references are closed forms.
ATV_PERF_CASE(s, {"path.neb-evaluators-cpu", Backend::cpu, Scope::warm_e2e, "Climbing band with LJ lists", {"lj"}})
{
    constexpr int count = 11;
    constexpr BigInt budget = 20;
    const int side = s.size(23);
    const double a = std::cbrt(4.);
    if (side * a < 2 * (kLjCutoff + kLjSkin) || side > std::cbrt(std::numeric_limits<int>::max() / (12 * count)))
        throw UsageError("FCC cell must span twice cutoff plus skin and fit the band coordinates");

    // Omit the final basis site. The last atom on the preceding site hops
    // by (0, a/2, -a/2) into that vacancy, with all other sites unchanged.
    cpu::Frame start(4 * side * side * side - 1);
    start.box = cpu::Box::cubic(side * a);
    for (int i = 0; i < start.nlocal(); ++i)
    {
        const int cell = i / 4;
        const int layer = cell / (side * side);
        const auto& site = kFccBasis[i % 4];
        start.span(kAtom_tag)[i] = i + 1;
        start.span(kAtom_type)[i] = 1;
        start.span(kAtom_mass)[i] = 1.;
        start.span(kAtom_x)[i] = (layer + site[0] + .25) * a;
        start.span(kAtom_y)[i] = ((cell / side) % side + site[1] + .25) * a;
        start.span(kAtom_z)[i] = (cell % side + site[2] + .25) * a;
    }
    auto end = start;
    end.span(kAtom_y)[end.nlocal() - 1] = (side - .25) * a;
    end.span(kAtom_z)[end.nlocal() - 1] = (side - .75) * a;
    cpu::LinearInterpolation expansion(std::move(end), count);
    BigInt updates = 0;
    auto run = [&] {
        cpu::Frame peak = start;
        std::array<cpu::path::internal::StaticForces, count> images;
        std::array<cpu::path::internal::StaticForces*, count> passes{};
        for (int i = 0; i < count; ++i)
        {
            images[i].set_units("metal");
            images[i].set_threads(s.threads());
            images[i].set_neighbor(cpu::NeighborList<>{kLjCutoff, kLjSkin});
            images[i].set_evaluator(cpu::PairLJCut{1., 1., kLjCutoff});
            passes[i] = &images[i];
        }
        cpu::path::internal::ImageForces forces(passes);
        cpu::path::BandLBFGS optimizer(8, .05, 1e-10);
        cpu::PathDriver driver;
        driver.set_units("metal");
        driver.set_threads(s.threads());
        driver.on(path::Phase::force).add_ref(forces);
        driver.on(path::Phase::couple).add(cpu::path::NebCoupling(2, true, 2));
        driver.on(path::Phase::search_direction).add_ref(optimizer);
        driver.on(path::Phase::convergence_check).add_ref(optimizer);
        driver.build();
        updates = driver.run(peak, expansion, budget);
        if (!std::isfinite(optimizer.max_force()))
            throw std::runtime_error("NEB: nonfinite projected force");
    };
    s.warmup(run);
    s.measure(budget, "update", run);
    s.metric("atoms", start.nlocal(), "count");
    s.metric("images", count, "count");
    s.metric("updates", updates, "count");
    s.check_invariant("budget", updates - budget, 0, "count", "Full band iteration budget");
}
} // namespace
