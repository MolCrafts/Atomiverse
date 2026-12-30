#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 SCC and analytic forces on a phosphorothioic acid chain",
                  {"chain"},
                  0.03,
                  1e-5})
{
    // HO–[P(=S)(OH)–O]n–H, 5n+3 atoms and 27n+6 orbitals.
    // Adjacent units are related by a half turn about the chain axis.
    const int n = s.size(90);
    cpu::Frame frame(5 * n + 3);
    frame.box = cpu::Box::cubic(4.48 * n + 40.);
    int i = 0;
    auto site = [&](int z, double x, double y, double w, int j) {
        const double sign = j % 2 ? -1. : 1.;
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 2.24 * j + x;
        frame.span(kAtom_y)[i] = sign * y;
        frame.span(kAtom_z)[i] = sign * w;
        ++i;
    };
    site(1, -2.04, 0.22, -0.46, 0);
    site(8, -1.12, 0, -0.6, 0);
    for (int j = 0; j < n; ++j)
    {
        site(15, 0, 0.98, 0, j);
        site(16, -0.73288763, 2.144, 1.36805691, j);
        site(8, 0.60066564, 1.934, -1.12124252, j);
        site(1, 0.54, 2.89, -1.00, j);
        site(8, 1.12, 0, 0.6, j);
    }
    site(1, 2.04, 0.22, 0.46, n - 1);
    cpu::semiempirical::GFN2 method;
    method.set_max_iter(250);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
}
} // namespace
