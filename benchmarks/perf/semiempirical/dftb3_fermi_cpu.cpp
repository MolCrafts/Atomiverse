/// @file benchmarks/perf/semiempirical/dftb3_fermi_cpu.cpp
/// @brief Molecular 3ob Fermi forces on all-trans polyenes.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "gfn1_polyene.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

// AMD EPYC 9754, C440H442 (2202 orbitals), one active thread each.
// 3ob-3-1, full third order, DampXH 4, k_B T supplied in Ha at 3000 K.
// Neutral start, atomic SCC tolerance 1e-10 e, up to 200 iterations.
// Best of five alternating pairs after warm-up. Python DFTB3.calc_forces
// on a prepared Frame took 49.6740 s (99.92% load). DFTB+ 26.1 with
// DivideAndConquer, PrintForces and WriteResultsTag took 61.9609 s
// (99.54% load). At 240 double bonds the reference exceeded 120 s.
// atv_perf run --case semiempirical.dftb3-fermi-cpu --variant polyene --size 220 --threads 1
ATV_PERF_CASE(s, {"semiempirical.dftb3-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob Fermi forces at 3000 K, --size in double bonds",
                  {"polyene"},
                  0.03,
                  1e-5})
{
    const int pairs = s.size(220);
    ATV::cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    DFTB3 method(DftbSkSet::ThreeOb, 3000.);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.)), 1e-7, "e", "Neutral polyene");
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - (10. * pairs + 2)), 1e-7, "e",
                      "Fermi filling conserves the valence electron count");
    if (pairs == 220)
    {
        s.check_oracle("mermin_energy", method.last_energy(), -24920.062364860656, 1e-5, 0., "eV",
                       "DFTB+ 26.1 results.tag, 3ob-3-1, ThirdOrderFull, DampXH 4, Fermi 3000 K, C440H442");
    }
    s.metric("free_energy", method.last_energy(), "eV");
    s.metric("entropy", method.last_entropy(), "k_B");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
}
} // namespace
