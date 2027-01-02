#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Additional molecular force comparison through Python on LiNa(H2O)40
// (122 atoms, +2 e, singlet, 0 K). Li and Na are 6.8 Å apart, with four
// and six waters in their first coordination shells. One AMD EPYC 9965
// thread, one warm-up, best of five alternating calls, 250 iterations max.
// GFN2.calc_forces (1e-8 e) took 0.11638 s vs 0.12804 s for xtb 6.8.0
// (repeat 0.11546 s vs 0.12643 s) and 0.11765 s vs 0.20635 s for
// tblite 0.8.0, both at accuracy 0.0005. With 36 waters (110 atoms)
// the same comparisons took 0.09325 s vs 0.10363 s for xtb 6.8.0
// (repeat 0.09179 s vs 0.10312 s) and 0.09547 s vs 0.16254 s for tblite 0.8.0.
// Each comparison checked energy, Mulliken charges and Cartesian forces.
ATV_PERF_CASE(s, {"semiempirical.gfn2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 SCC and analytic forces on a phosphorothioic acid chain",
                  {"chain"},
                  0.03,
                  1e-5})
{
    // atv_perf run --case semiempirical.gfn2-cpu --size 90 --threads 1 --warmup 0 --repeats 1 --json -
    // One warm-up round, then best of five alternating rounds on one AMD EPYC 9965 thread.
    // The chain has 453 atoms and 2436 AOs.
    // calc_forces at 1e-8 e took 21.1617 s.
    // xtb mol.xyz --gfn 2 --grad --chrg 0 --uhf 0 --etemp 0 --acc 0.0005
    // --iterations 250 --norestart --parallel 1 --json took 30.7691 s with xtb 6.8.0.
    // Molecular neighbor check at size 9 (48 atoms), one AMD EPYC 9965 thread,
    // 0 K, same thresholds and iteration cap. After one warm-up, two alternating
    // rounds took 0.123 and 0.132 s for Python calc_forces, 0.455 and 0.943 s
    // for the xtb 6.8.0 command above (including startup), and 0.184 and 0.183 s
    // for tblite 0.8.0 Calculator construction and singlepoint at accuracy 0.0005.
    // Differences from xtb 6.8.0 stayed below 3.7e-9 eV, 1.7e-8 e and 8.4e-8 eV/Å.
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
