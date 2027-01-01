/// @file benchmarks/perf/semiempirical/dftb0_fermi_cpu.cpp
/// @brief Thermal non-SCC forces on all-trans polyenes.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "polyene.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// AMD EPYC 9754, one active thread each, C1440H1442 (7202 orbitals).
// Best of five alternating pairs after warm-up, mio-1-1, SCC=No, k_B T
// supplied in Hartree at 3000 K. Python DFTB0.calc_forces on a prepared
// Frame took 67.3781 s (99.99% load). The DFTB+ 26.1 executable with
// PrintForces and WriteResultsTag took 90.6957 s (99.86% load).
// At 760 double bonds the reference exceeded 120 s.
// atv_perf run --case semiempirical.dftb0-fermi-cpu --variant polyene --size 720 --threads 1
ATV_PERF_CASE(s, {"semiempirical.dftb0-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio-1-1 Fermi filling and forces at 3000 K, --size in double bonds",
                  {"polyene"},
                  0.03,
                  1e-5})
{
    const int pairs = s.size(720);
    ATV::cpu::Frame frame(4 * pairs + 2);
    frame.box = ATV::cpu::Box::orthorhombic(3. * pairs + 40., 0.1 * pairs + 40., 40.);
    polyene(frame, pairs);
    DFTB0 method(DftbBoundary::cluster, DftbSkSet::MioSketch, 0, 3000.);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.)), 1e-7, "e", "Neutral polyene");
    const auto occ = method.last_occupations();
    s.check_invariant("electron_count", std::abs(std::accumulate(occ.begin(), occ.end(), 0.) - (10. * pairs + 2)), 1e-7,
                      "e", "Fermi filling conserves the valence electron count");
    if (pairs == 720)
    {
        s.check_oracle("mermin_energy", method.last_energy(), -81902.18764618873, 1e-5, 0., "eV",
                       "DFTB+ 26.1 results.tag, mio-1-1, SCC=No, Fermi 3000 K, C1440H1442");
    }
    s.metric("free_energy", method.last_energy(), "eV");
    s.metric("entropy", method.last_entropy(), "k_B");
}
} // namespace
