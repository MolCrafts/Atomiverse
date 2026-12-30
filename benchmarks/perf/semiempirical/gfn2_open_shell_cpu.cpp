#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// Alkyl doublets, AMD EPYC 9655, one thread, best of five alternating force calls.
// atv_perf run --case semiempirical.gfn2-open-shell-cpu --size 384 --threads 1
// C384H769 native 14.7516 s, xtb 25.3516 s. C640H1281 Python
// GFN2(multiplicity=2).calc_forces 55.6323 s, xtb 100.6496 s. Both use tol 2e-9.
// xtb 6.8.0 mol.xyz --gfn 2 --chrg 0 --uhf 1 --etemp 0 --grad --acc 0.0001
// --iterations 500 --norestart --json --parallel 1
ATV_PERF_CASE(s, {"semiempirical.gfn2-open-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 SCC and analytic forces on a terminal alkyl radical",
                  {"alkyl"},
                  0.03,
                  1e-5})
{
    // Planar zigzag backbone with one terminal H omitted, C_n H_(2n+1).
    const int n = s.size(80);
    cpu::Frame frame(3 * n + 1);
    frame.box = cpu::Box::cubic(4. * n + 30.);
    auto atom = [&](int i, int number, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = number == 6 ? 12.011 : 1.008;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    };
    for (int i = 0; i < n; ++i)
    {
        const double sign = i % 2 ? -1. : 1.;
        const double x = 1.26 * i;
        const double y = 0.445 * sign;
        atom(3 * i, 6, x, y, 0.);
        atom(3 * i + 1, 1, x, y + 0.63 * sign, 0.89);
        atom(3 * i + 2, 1, x, y + 0.63 * sign, -0.89);
        if (i == n - 1)
            atom(3 * n, 1, x + 0.89, y - 0.63 * sign, 0.);
    }
    cpu::semiempirical::GFN2 model{0, 2};
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.check_invariant("residual", model.last_scc_residual(), model.tol(), "a.u.", "Maximum SCC residual");
    const auto& q = model.last_charges();
    s.check_invariant("net_charge", std::abs(std::accumulate(q.begin(), q.end(), 0.)), 1e-8, "e", "Neutral doublet");
}
} // namespace
