/// @file benchmarks/perf/semiempirical/dftb2_onsite_gamma_cpu.cpp
/// @brief On-site SCC stress at Gamma in a distorted water crystal.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "water_crystal.h"

#include <numeric>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// atv_perf run --case semiempirical.dftb2-onsite-gamma-cpu --size 3 --threads 1
// AMD EPYC 9965, one thread each, 3 x 3 x 3 cells (162 atoms). The 2 x 2 x 2
// call took 0.022 s. Neutral mio-1-1 water at 0 K, SCC and Ewald 1e-11,
// no charge restart. Best of five alternating runs after one warm-up each:
// Python calc_stress 0.212386 s, DFTB+ 26.1 with CalculateForces and stress
// 0.632639 s including startup and results.tag output. Compared energy, every
// gross charge and all nine stress entries on every call.
ATV_PERF_CASE(s, {"semiempirical.dftb2-onsite-gamma-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Restricted mio on-site correction and stress, --size cells per edge",
                  {"stress"}})
{
    const int n = s.size(3);
    cpu::Frame frame(6 * n * n * n);
    water_crystal(frame, n);
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::lattice};
    model.set_convergence(1e-11);
    model.set_max_iter(300);
    model.set_ewald(10., 1e-11);
    model.set_onsite_correction(
        std::vector<DftbOnsiteIntegral>{{1, {0}, {0}}, {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}});
    auto run = [&] { model.calc_stress(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("xy", model.last_stress()[3], "eV/A^3");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("block_residual", model.last_scc_residual(), model.tol(), "e", "Maximum charge or block change");
    if (n == 3)
    {
        s.check_oracle("stress_xy", model.last_stress()[3], -0.00172508809, 1e-5, 0., "eV/A^3",
                       "DFTB+ 26.1 results.tag stress, mio-1-1, Gamma, 162 atoms");
    }
    const auto q = model.last_charges();
    s.check_invariant("net_charge", std::accumulate(q.begin(), q.end(), 0.), 1e-7, "e", "Neutral water crystal");
}
} // namespace
