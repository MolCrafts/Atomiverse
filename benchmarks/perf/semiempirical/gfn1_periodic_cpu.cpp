#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "water_crystal.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn1-periodic-cpu --threads 1 --size 4
// tblite 0.8.0 GFN1-xTB, distorted skew water crystal, all axes periodic,
// 0 K, accuracy 5e-5 (1e-9 e), mixer 0.4 and 250 iterations.
// AMD EPYC 9754, 384 atoms (4 x 4 x 4). The next cube exceeded 120 s.
// Best of five alternating Python calls after one warm-up per method,
// one computing thread each (CPU time / wall time 0.999 for both best calls).
// GFN1.calc_forces 5.924352 s, tblite 0.8.0 Calculator.singlepoint 19.153919 s.
// Fresh calculators. Each pair checked energy, charges and every signed force.
ATV_PERF_CASE(s, {"semiempirical.gfn1-periodic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic GFN1 analytic forces on a skew water crystal",
                  {"water"},
                  0.03,
                  1e-5})
{
    const int n = s.size(4);
    cpu::Frame frame(6 * n * n * n);
    water_crystal(frame, n);
    double residual = 0.;
    auto run = [&] {
        cpu::semiempirical::GFN1 method(0, 1, 0., cpu::semiempirical::DftbBoundary::lattice);
        method.set_convergence(1e-9);
        method.calc_forces(frame);
        residual = method.last_scc_residual();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (n == 4)
    {
        s.check_oracle("energy", frame.meta.get(kEnergy), -20098.015957201365, 1e-4, 0., "eV", "tblite 0.8.0, energy");
        s.check_oracle("Fx", frame.span(kAtom_fx)[0], .12289514, 1e-3, 0., "eV/A", "tblite 0.8.0, negative gradient");
    }
    s.check_invariant("scc", residual, 1e-9, "e", "Largest shell residual");
}
} // namespace
