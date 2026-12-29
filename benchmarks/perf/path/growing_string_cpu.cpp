#include "../core/perf.h"
#include "atomiverse/cpu/path/growing_string.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case path.growing-string-cpu --size 131072 --threads 1 --warmup 1 --repeats 5
// AMD EPYC 9655, 131,072 atoms, 17 images, one thread, load 185–207. Best of five after one warm-up:
// 0.309094 s native, 0.440353 s for band.run(start, end) in Python with the same prebuilt inputs.
// Independent dimers stretch symmetrically from 1 to 3 Å. For q=r-2 the
// synchronized path has energy q^4-2q^2 per bond, with no iterative oracle.
ATV_PERF_CASE(s, {"path.growing-string-cpu", Backend::cpu, Scope::warm_e2e, "Double-ended growing string", {"class2"}})
{
    const int n = s.size(131072);
    if (n < 2 || n % 2 != 0)
        throw UsageError("Expected a positive even atom count");
    const int side = std::max(2, static_cast<int>(std::ceil(std::cbrt(n / 2))));
    cpu::Frame start(n);
    start.box = cpu::Box::cubic(4.0 * side);
    for (int i = 0; i < n; ++i)
    {
        const int j = i / 2;
        const int layer = j / side / side;
        start.span(kAtom_tag)[i] = i + 1;
        start.span(kAtom_type)[i] = 1;
        start.span(kAtom_mass)[i] = 1;
        start.span(kAtom_x)[i] = 2 + 4 * (j % side) + (i % 2 ? 0.5 : -0.5);
        start.span(kAtom_y)[i] = 2 + 4 * (j / side % side);
        start.span(kAtom_z)[i] = 2 + 4 * layer;
    }
    start.clear_tag_index();
    start.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        start.add_bond(i + 1, i + 2, 1);
    auto end = start;
    for (int i = 0; i < n; ++i)
        end.span(kAtom_x)[i] += i % 2 ? 1 : -1;

    cpu::path::GrowingString band(std::sqrt(n) / 16, .01, 100, 1e-9);
    band.set_units("metal");
    band.set_evaluator(cpu::BondClass2({{1, 2., -2., 0., 1.}}));
    auto run = [&] { band.run(start, end); };
    s.warmup(run);
    s.measure(1, "path", run);
    if (!band.joined() || !band.converged() || band.n_images() != 17)
        throw std::runtime_error("Expected a stationary 17-image string");
    s.metric("atoms", n, "count");
    s.metric("images", band.n_images(), "count");
    s.check_invariant("barrier", (band.max_energy() - band.energy(0)) / (n / 2.0) - 1., 1e-8, "eV",
                      "Quartic saddle at 2 Angstrom per synchronized dimer");
}
} // namespace
