/// @file benchmarks/perf/semiempirical/dftb3_charge_cpu.cpp
/// @brief 3ob-3-1 hydrated acetate at 0 K, full third order, DampXH exponent 4.
/// AMD EPYC 9754, one active thread each (per-thread CPU ticks), one-minute load 38.6 to 77.4.
/// Acetate and 341 waters (1030 atoms, 2065 orbitals) filled the largest complete grid under
/// 120 s per call. DFTB+ 26.1 reached the limit on the next grid of 510 waters.
/// Best of five alternating fresh solves after one warm-up each, SCC 1e-10 e, charge -1 e.
/// Python calc_forces plus energy and charges took 30.218 s. DFTB+ 26.1 set_geometry,
/// get_energy, get_gross_charges and get_gradients took 47.212 s. Every pair compared
/// the energy, individual gross charges and signed forces on identical coordinates.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "hydrated_acetate.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb3-charge-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Acetate forces, --size in water molecules",
                  {"acetate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int waters = s.size(341);
    cpu::Frame frame(7 + 3 * waters);
    hydrate_acetate(frame, true);
    DFTB3 method(DftbSkSet::ThreeOb, -1);
    method.set_convergence(1e-10);
    method.set_max_iter(200);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            call();
    });
    if (waters == 341)
    {
        s.check_oracle("energy", method.last_energy(), -38155.76280693382, 1e-5, 0., "eV",
                       "DFTB+ 26.1, 3ob-3-1 acetate with 341 waters, Charge -1, ThirdOrderFull, DampXH 4, SCC 1e-10 e");
    }
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
    const auto q = method.last_charges();
    s.check_invariant("charge_error", std::abs(std::accumulate(q.begin(), q.end(), 0.) + 1.), 1e-5, "e",
                      "Acetate contributes one extra electron and each water is neutral.");
}
} // namespace
