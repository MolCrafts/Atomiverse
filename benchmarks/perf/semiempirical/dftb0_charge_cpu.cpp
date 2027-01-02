/// @file benchmarks/perf/semiempirical/dftb0_charge_cpu.cpp
/// @brief Non-SCC mio-1-1 forces for acetate in a finite water cluster at 0 K.
/// AMD EPYC 9754, four active threads each (per-thread CPU ticks), one-minute load 42–71.
/// Acetate with 1329 waters (3994 atoms, 7993 orbitals) was the largest complete cubic grid
/// under 120 s per call. The next grid, 1726 waters, exceeded that limit in DFTB+ 26.1.
/// Best of five alternating calls after one warm-up each, on the same coordinates at charge -1 e.
/// Python calc_forces plus energy and charges took 54.334 s. DFTB+ 26.1 set_coords, energy,
/// gradients and gross charges took 71.303 s. Both reused the calculator, with SCC off.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "hydrated_acetate.h"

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
    cpu::Frame frame(7 + 3 * waters);
    hydrate_acetate(frame, false);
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
