#pragma once

#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "polyene.h"

#include <cmath>

namespace atv_perf
{
// C240H242 (120 double bonds), 300 K, one AMD EPYC 9655 thread, GeForce RTX 5090.
// Best of two alternating warm calls, same geometry and settings as below.
// Python calc_forces and retrieval of all levels and the gap took 3.092 s on
// CPU and 1.240 s on CUDA. The gap was 1.18696675 eV. With accuracy 0.0001
// and 500 iterations allowed, xtb 6.8.0 --grad --json took 4.589 s and
// tblite 0.8.0 Calculator.singlepoint with orbital retrieval took 5.852 s.
inline void gfn1_polyene(Session& s)
{
    using namespace ATV;
    const int pairs = s.size(280);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN1 model{0, 1, 300};
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.metric("gap", model.last_homo_lumo_gap(), "eV");
    if (pairs == 120)
    {
        s.check_oracle("gap", model.last_homo_lumo_gap(), 1.18696675, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 C240H242, 300 K, --acc 0.0001 --iterations 500 --grad --json");
    }
    if (pairs == 280)
    {
        s.check_oracle("gap", model.last_homo_lumo_gap(), 1.18180116, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 C560H562, 300 K, --acc 0.0001 --iterations 500 --grad --json");
    }
    s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
    s.check_invariant("level_count",
                      std::abs(static_cast<double>(model.last_orbital_energies().size()) - (12. * pairs + 4.)), 0.,
                      "count", "One level per spatial orbital");
}
} // namespace atv_perf
