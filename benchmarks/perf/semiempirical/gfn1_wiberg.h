#pragma once
#include "../core/perf.h"
#include "polyene.h"

#include <cmath>

namespace atv_perf
{
// semiempirical.gfn1-wiberg-{cpu,cuda} --size 220 --threads 1: all-trans
// C440H442, 300 K, maximum shell residual 2e-9 e. Median of five calls after
// one warm-up: 16.75 s on one AMD EPYC 9655 thread and 4.61 s on a GeForce
// RTX 5090. xtb 6.8.0 took 26.5 s on one thread of that CPU.
template <class Method>
void gfn1_wiberg(Session& s)
{
    const int pairs = s.size(220);
    ATV::cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(ATV::kAtom_mass)[i] = frame.span(ATV::kAtom_atomic_number)[i] == 6 ? 12.011 : 1.008;
    Method method{0, 1, 300};
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    auto run = [&] {
        method.calc_energy(frame);
        return method.last_bond_orders();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto orders = method.last_bond_orders();
    const auto n = static_cast<std::size_t>(frame.nlocal());
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
    if (pairs == 220)
    {
        s.check_oracle("terminal_cc", orders[3], 1.860782496417687, 1e-5, 0., "1",
                       "xtb 6.8.0 --gfn 1 --wbo --acc 0.0001 --etemp 300 on C440H442, entry 1,4");
    }
    s.check_invariant("terminal_symmetry", std::abs(orders[3] - orders[3 * n]), 0., "1",
                      "The terminal C=C order is symmetric in the two carbon indices");
}
} // namespace atv_perf
