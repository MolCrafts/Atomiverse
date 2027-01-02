/// @file benchmarks/perf/semiempirical/dftb3_ion_fermi_cpu.cpp
/// @brief Fermi filling of acetate in a water cluster at 10000 K.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "hydrated_acetate.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;

// AMD EPYC 9965, one active thread each. Acetate (-1 e) and 62 waters
// form the first complete grid above 0.1 s (193 atoms). Both used 3ob-3-1,
// full third order, DampXH 4, SCC tolerance 1e-10 e, k_B T in Ha and no restart.
// Best of five alternating pairs after one warm-up with local SK files.
// Python calc_forces on a prepared Frame took 0.197694 s. DFTB+ 26.1 took
// 0.863604 s including startup, the relatively robust solver and results.tag.
// Each pair checked both energies, occupations, charges, entropy and forces.
ATV_PERF_CASE(s, {"semiempirical.dftb3-ion-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Thermal 3ob acetate forces at 10000 K, --size in water molecules",
                  {"acetate"},
                  0.03,
                  1e-5})
{
    using namespace ATV::cpu::semiempirical;
    const int waters = s.size(62);
    ATV::cpu::Frame frame(7 + 3 * waters);
    hydrate_acetate(frame, true);
    DFTB3 method(DftbSkSet::ThreeOb, -1, 10000.);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto q = method.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.) + 1.), 1e-7, "e",
                      "Water preserves the acetate charge");
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - (24. + 8. * waters)), 1e-7, "e",
                      "Fermi filling conserves the electron count of the anion");
    if (waters == 62)
    {
        constexpr auto source = "DFTB+ 26.1 results.tag, 3ob-3-1 acetate and 62 waters, charge -1, Fermi 10000 K";
        s.check_oracle("mermin_energy", method.last_energy(), -7185.567074482987, 1e-4, 0., "eV", source);
        s.check_oracle("entropy", method.last_entropy(), .816618413563, 1e-5, 0., "k_B", source);
    }
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
}
} // namespace
