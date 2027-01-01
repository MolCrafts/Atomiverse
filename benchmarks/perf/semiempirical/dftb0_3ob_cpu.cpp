/// @file benchmarks/perf/semiempirical/dftb0_3ob_cpu.cpp
/// @brief Forces on an isolated urea cluster cut from a tetragonal crystal.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "urea.h"

#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// 400 urea molecules (3200 atoms, 8000 orbitals), AMD EPYC 9655, one busy thread per program.
// Best of five alternating warm Python calls, calc_forces plus energy and charges 61.7139 s,
// DFTB+ 26.1 set_geometry, gradients, energy and charges 76.2457 s. Native best 61.9801 s.
// atv_perf run --case semiempirical.dftb0-3ob-cpu --variant urea --size 400 --threads 1 --steps 1
ATV_PERF_CASE(s, {"semiempirical.dftb0-3ob-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Non-SCC 3ob urea cluster forces, --size in molecules",
                  {"urea"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    cpu::Frame frame(8 * s.size(400));
    place_urea(frame);
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::ThreeOb);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (ATV::BigInt i = 0; i < calls; ++i)
            call();
    });
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e",
                      "Neutral closed-shell urea cluster");
}
} // namespace
