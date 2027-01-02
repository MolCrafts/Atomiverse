#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "nddo_water.h"

#include <array>
#include <cmath>
#include <span>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.ipea-observables-cpu --size 40 --threads 1
// Neutral cluster at 300 K. Best of two alternating calls after warm-up on
// one AMD EPYC 9965 thread each (CPU/wall > 0.99). Python calc_energy and
// both getters took 0.11739 s, tblite 0.8.0 IPEA1-xTB singlepoint 0.24393 s,
// xtb 6.8.0 singlepoint with param_ipea-xtb.txt 0.23658 s, including both
// result queries. Accuracy 0.01 (1e-8 Eh, 2e-7 e), at most 250 iterations.
// Use the full tblite matrix for comparison. xtb returns zero for some
// distant entries (rows 81 and 118, zero-based, give -0.001083 in tblite).
// All nonzero xtb entries agree with tblite within 2e-8. The full matrix
// agrees with tblite within 3e-8 and the dipole within 3e-6 e Bohr.
ATV_PERF_CASE(s, {"semiempirical.ipea-observables-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA ground-state energy, Wiberg matrix and dipole on a distorted water cluster",
                  {"water"}})
{
    auto frame = nddo_water::water_cluster(s.size(40));
    cpu::semiempirical::IPEA method;
    method.set_convergence(2e-7);
    std::span<const double> orders;
    std::array<double, 3> dipole{};
    auto run = [&] {
        method.calc_energy(frame);
        orders = method.last_bond_orders();
        dipole = method.last_dipole();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell population residual");
    s.check_invariant("symmetry", std::abs(orders[1] - orders[frame.nlocal()]), 0., "1", "Symmetric O-H bond order");
    if (frame.nlocal() == 120)
    {
        s.check_oracle("first_oh", orders[1], 0.99549574, 1e-4, 0., "1", "tblite 0.8.0 IPEA1-xTB bond-orders");
        s.check_oracle("dipole_y", dipole[1], 27.17005141, 1e-4, 0., "e Bohr", "tblite 0.8.0 IPEA1-xTB dipole");
    }
    s.metric("oh", orders[1], "1");
    s.metric("dipole", std::hypot(dipole[0], dipole[1], dipole[2]), "e Bohr");
}
} // namespace
