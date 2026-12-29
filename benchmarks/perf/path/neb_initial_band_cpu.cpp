#include "../core/perf.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"

#include <array>
#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case path.neb-initial-band-cpu --size 29 --steps 1 --threads 1 --warmup 1 --repeats 5 --json -
// AMD EPYC 9655, one thread, best of five for 29³ dimers (48,778 atoms per image, five images).
// Native 0.02194 s. Python 3.12.3 NEB(end, interiors, 2., climbing=False), set_evaluator and
// run(start, 1) on preconstructed Frames including import and export 0.13876 s.
// Reference is the closed-form quartic and Henkelman–Jónsson (2000) projection, with no executable timing.
ATV_PERF_CASE(s, {"path.neb-initial-band-cpu", Backend::cpu, Scope::warm_e2e, "Prescribed Cartesian NEB", {"class2"}})
{
    const int side = s.size(29);
    if (side < 1 || side > 415 || s.steps(1) != 1)
        throw UsageError("Use a side in [1,415] and one evaluation");
    const int dimers = side * side * side;
    const int n = 2 * dimers;
    cpu::Frame initial(n);
    initial.box = cpu::Box::cubic(4.0 * side);
    for (int i = 0; i < n; ++i)
    {
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_type)[i] = 1;
    }
    initial.clear_tag_index();
    initial.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        initial.add_bond(i + 1, i + 2, 1);

    auto place = [&](cpu::Frame& f, double dx, double dy) {
        for (int i = 0; i < n; ++i)
        {
            const int j = i / 2;
            const int layer = j / side / side;
            const double sign = i % 2 == 0 ? -0.5 : 0.5;
            f.span(kAtom_x)[i] = 2 + 4 * (j % side) + sign * dx;
            f.span(kAtom_y)[i] = 2 + 4 * (j / side % side) + sign * dy;
            f.span(kAtom_z)[i] = 2 + 4 * layer;
        }
    };
    place(initial, 1, 0);
    std::array<cpu::Frame, 4> tail{initial, initial, initial, initial};
    place(tail[0], 1, .75);
    place(tail[1], 1.875, 1);
    place(tail[2], 2, 1.5);
    place(tail[3], 2.875, 0);
    cpu::internal::PrescribedBand expansion(initial, tail);
    cpu::path::BandLBFGS optimizer;
    cpu::PathDriver driver;
    driver.set_threads(s.threads());
    driver.set_units("metal");
    using path::Phase;
    driver.on(Phase::force).add(cpu::ZeroStress{}, -998).add(cpu::BondClass2({{1, 2., -2., 0., 1.}}));
    driver.on(Phase::couple).add(cpu::path::NebCoupling(2., false));
    driver.on(Phase::search_direction).add_ref(optimizer);
    driver.on(Phase::convergence_check).add_ref(optimizer);
    s.instrument(driver);
    driver.build();
    double energy = 0;
    auto run = [&] {
        auto frame = initial;
        driver.run(frame, expansion, 1);
        energy = frame.meta.get(kEnergy) / dimers;
    };
    s.warmup(run);
    s.measure(1, "evaluation", run);
    s.attach(driver);
    s.metric("atoms", n, "count");
    s.metric("images", expansion.n_replicas(), "count");
    s.check_invariant("peak_energy", energy + 127. / 4096, 1e-10, "eV", "Quartic at bond length 17/8 per dimer");
    // Largest projected force is on image 3. Independent dimer projection in test_path.py.
    s.check_invariant("max_force", optimizer.max_force() - std::hypot(1.2138236321064614, .9552945284258454), 1e-8,
                      "eV/Angstrom", "Improved tangent parallel to (1,4,0)");
}
} // namespace
