#include "../core/perf.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/replica/internal/prescribed_band.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case path.neb-initial-band-cpu --size 29 --steps 1 --threads 1 --warmup 1 --repeats 5 --json -
// Five images of 29³ dimers (48,778 atoms per image). For the Python scope, start with the
// same preconstructed Frames and time NEB(end, interiors, 2., climbing=False), set_evaluator
// and run(start, 1) together, including import and export.
// With --variant relax --size 25000 --steps 20, subdivide each segment in four (17 images).
// Time the same Python calls with ftol=1e-10 and run(start, 20), using prebuilt Frames and evaluator.
// AMD EPYC 9655, 1 thread, 17 images of 25,000 dimers, 20 evaluations, warm Python best of three:
// 1.166 s with full history vectors, 1.100 s with interior history vectors.
// Reference is the closed-form quartic and Henkelman–Jónsson (2000) projection, with no executable timing.
// Python NEB.run(start, 500), 17 prebuilt images of 256 sites, t=i/16, s=sin(pi*t).
// q=x-x_ref=2t-1+0.05*(-1)^j*s, x_ref=4j+2, y=0.1s, z=0. Two vectorized callbacks sum
// (q²-1)²+y²+z² and 3(q-mean(q))² per site. k=2, memory=8, max_step=0.05, climb_after=5, ftol=1e-8.
// AMD EPYC 9655, one thread, load average 119, perf_counter best of five after one warmup:
// 0.23545 s, converged in 198 iterations. Closed-form barrier 256, no timed reference.
ATV_PERF_CASE(
    s, {"path.neb-initial-band-cpu", Backend::cpu, Scope::warm_e2e, "Prescribed Cartesian NEB", {"class2", "relax"}})
{
    const bool relax = s.variant() == "relax";
    const int size = s.size(relax ? 25000 : 29);
    const BigInt steps = s.steps(relax ? 20 : 1);
    if (relax && (size < 1 || size > std::numeric_limits<int>::max() / (17 * 6) || steps != 20))
        throw UsageError("Use a positive dimer count within band capacity and 20 evaluations");
    if (!relax && (size < 1 || size > 415 || steps != 1))
        throw UsageError("Use a side in [1,415] and one evaluation");
    const int side = relax ? static_cast<int>(std::ceil(std::cbrt(size))) : size;
    const int dimers = relax ? size : side * side * side;
    const int n = 2 * dimers;
    cpu::Frame initial(n);
    // Keep even the longest dimer below half the box length for a one-cell lattice.
    initial.box = cpu::Box::cubic(4.0 * std::max(2, side));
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
    constexpr std::array<double, 5> dx{1, 1, 1.875, 2, 2.875};
    constexpr std::array<double, 5> dy{0, .75, 1, 1.5, 0};
    place(initial, dx.front(), dy.front());
    const int subdivisions = relax ? 4 : 1;
    std::vector<cpu::Frame> tail;
    tail.reserve((dx.size() - 1) * subdivisions);
    for (int i = 1; i <= 4; ++i)
    {
        for (int j = 1; j <= subdivisions; ++j)
        {
            const double t = static_cast<double>(j) / subdivisions;
            place(tail.emplace_back(initial), std::lerp(dx[i - 1], dx[i], t), std::lerp(dy[i - 1], dy[i], t));
        }
    }
    cpu::internal::PrescribedBand expansion(initial, tail);
    cpu::path::BandLBFGS optimizer(8, .05, relax ? 1e-10 : .05);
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
        if (driver.run(frame, expansion, steps) != steps)
            throw std::runtime_error("NEB stopped before the requested evaluation count");
        energy = frame.meta.get(kEnergy) / dimers;
    };
    s.warmup(run);
    s.measure(static_cast<double>(steps), "evaluation", run);
    s.attach(driver);
    s.metric("atoms", n, "count");
    s.metric("images", expansion.n_replicas(), "count");
    if (relax)
    {
        // The common dimer count cancels in the projected force and two-loop updates.
        // Solve for one relative vector v per image: the right atom has x = v/2,
        // F = -4q(q²-1)v/|v| before projection, q = |v|-2. Use the evaluated geometry.
        s.check_oracle("peak_energy", energy, -.02175189885155522, 0., 1e-8, "eV",
                       "Quartic dimer, improved tangent, Nocedal two-loop recursion (m=8), step 20, 60-digit Decimal");
        return;
    }
    s.check_invariant("peak_energy", energy + 127. / 4096, 1e-10, "eV", "Quartic at bond length 17/8 per dimer");
    // Largest projected force is on image 3. Independent dimer projection in test_path.py.
    s.check_invariant("max_force", optimizer.max_force() - std::hypot(1.2138236321064614, .9552945284258454), 1e-8,
                      "eV/Angstrom", "Improved tangent parallel to (1,4,0)");
}
} // namespace
