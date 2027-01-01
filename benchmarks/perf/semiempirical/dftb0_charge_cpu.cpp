/// @file benchmarks/perf/semiempirical/dftb0_charge_cpu.cpp
/// @brief Non-SCC mio-1-1 forces for acetate in a finite water cluster at 0 K.
/// AMD EPYC 9754, four active threads each (per-thread CPU ticks), one-minute load 42–71.
/// Acetate with 1329 waters (3994 atoms, 7993 orbitals) was the largest complete cubic grid
/// under 120 s per call. The next grid, 1726 waters, exceeded that limit in DFTB+ 26.1.
/// Best of five alternating calls after one warm-up each, on the same coordinates at charge -1 e.
/// Python calc_forces plus energy and charges took 54.334 s. DFTB+ 26.1 set_coords, energy,
/// gradients and gross charges took 71.303 s. Both reused the calculator, with SCC off.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb0-charge-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Acetate forces, --size in water molecules",
                  {"acetate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int waters = s.size(1329);
    int side = static_cast<int>(std::cbrt(waters + 2));
    if (side * side * side < waters + 2)
        ++side;
    cpu::Frame frame(7 + 3 * waters);
    frame.box = cpu::Box::cubic(3.25 * side + 42.);
    int a = 0;
    auto atom = [&](int species, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[a] = species;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = z;
        ++a;
    };
    atom(6, 0., 0., 0.);
    atom(6, 1.52, .02, .01);
    atom(8, 2.16, 1.08, -.04);
    atom(8, 2.13, -1.1, .07);
    atom(1, -.36, .98, .14);
    atom(1, -.39, -.62, .83);
    atom(1, -.33, -.39, -.96);
    // Acetate occupies two sites of the 3.25 Å oxygen grid.
    for (int p = 0; a < frame.nlocal(); ++p)
    {
        const int i = p / (side * side) - side / 2;
        const int j = p / side % side - side / 2;
        const int k = p % side - side / 2;
        if ((i == 0 || i == 1) && j == 0 && k == 0)
            continue;
        atom(8, 3.25 * i, 3.25 * j, 3.25 * k);
        atom(1, 3.25 * i + .96, 3.25 * j, 3.25 * k);
        atom(1, 3.25 * i - .24, 3.25 * j + .93, 3.25 * k + .1);
    }
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, -1);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = method.last_charges();
    s.check_invariant("charge_error", std::abs(std::accumulate(q.begin(), q.end(), 0.) + 1.), 1e-5, "e",
                      "Acetate contributes one extra electron and each water is neutral.");
}
} // namespace
