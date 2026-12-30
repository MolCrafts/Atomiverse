#include "atomiverse/cpu/semiempirical/ipea.h"
#include "nddo_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.ipea-open-shell-cpu --size 128 --threads 1
// Compare with tblite 0.8.0 IPEA1-xTB, three independent 300 K states
// (Q, M) = (0, 2), (+1, 1), (-1, 1), accuracy 0.01, 250 iterations.
// AMD EPYC 9655, 384 atoms, one thread each, best of five alternating calls
// after warm-up. Atomiverse 23.1440 s, tblite 37.0909 s.
ATV_PERF_CASE(s, {"semiempirical.ipea-open-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA analytic forces and both vertical gaps for an NH2 radical in water",
                  {"doublet"},
                  0.03,
                  1e-5})
{
    auto frame = nddo_water::water_cluster(s.size(128));
    frame.span(kAtom_atomic_number)[0] = 7;
    frame.span(kAtom_mass)[0] = 14.007;
    cpu::semiempirical::IPEA method(0, 2);
    method.set_convergence(2e-7);
    method.set_compute_vip(true);
    method.set_compute_vea(true);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1., "call", run);
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "shell population residual");
    s.metric("vip", method.last_vip(), "eV");
    s.metric("vea", method.last_vea(), "eV");
}
} // namespace
