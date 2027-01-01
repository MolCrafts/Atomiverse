#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "polyene.h"

#include <cmath>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-wiberg-cpu --size 280 --threads 1
// Neutral all-trans polyene at 0 K. xtb 6.8.0 mol.xyz --gfn 2 --wbo --etemp 0
// --acc 0.0001 --iterations 500 --chrg 0 --uhf 0 --norestart --parallel 1 --json
// AMD EPYC 9754, C560H562 (1122 atoms), one active thread each (CPU/wall > 0.998).
// Best of five alternating pairs after warm-up, SCC tolerance 2e-9 e, 500 iterations maximum.
// Python GFN2.calc_energy(frame) then last_bond_orders() took 49.9887 s, xtb 6.8.0 took 91.3256 s.
// All 1123 printed bond orders agreed within 7.6e-10.
ATV_PERF_CASE(s, {"semiempirical.gfn2-wiberg-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 energy and Wiberg bond orders on an all-trans polyene, size in double bonds",
                  {"polyene"},
                  0.03,
                  1e-5})
{
    const int pairs = s.size(280);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    std::vector<double> orders;
    auto run = [&] {
        method.calc_energy(frame);
        orders = method.last_bond_orders();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
    if (pairs == 280)
    {
        s.check_oracle("terminal_ch", orders.at(2), 0.9794181750605534, 1e-5, 0., "1",
                       "xtb 6.8.0 wbo entry 1,3 on C560H562 at 0 K with --acc 0.0001");
    }
    const auto n = static_cast<std::size_t>(frame.nlocal());
    s.check_invariant("terminal_symmetry", std::abs(orders.at(3) - orders.at(3 * n)), 0., "1",
                      "Exchanging the atom indices leaves the terminal C=C order unchanged");
}
} // namespace
