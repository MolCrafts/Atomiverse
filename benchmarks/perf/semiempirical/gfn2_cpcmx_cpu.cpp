#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Hydroxy-terminated polyoxymethylene, HO(CH2O)nH. The backbone zigzags
// in the xy plane, with equivalent hydrogens above and below each carbon.
// Size counts repeat units. Positions are in Angstrom.
// atv_perf run --case semiempirical.gfn2-cpcmx-cpu --size 128 --threads 1
// One AMD EPYC 9754 thread, one warm-up and five alternating pairs at 0 K
// electronic temperature, 298.15 K solution, 1 M gas and solution. At 515
// atoms Python GFN2.calc_energy took 12.9473 to 22.9616 s at 1e-8 e.
// xtb 6.8.0 with CPCM-X 1.1.0 took 104.0084 to 113.9096 s for the same XYZ
// with --gfn 2 --cpcmx water --etemp 0 --acc 0.0005 --iterations 250
// --norestart --parallel 1. Both used at least 99.5% of one thread.
// Best times give 8.03x. All pairs agreed within 7.3e-7 eV for solution,
// 3.1e-8 eV for conductor and 2.4e-8 e for charges. At 579 atoms the
// reference exceeded the 120 s limit.
ATV_PERF_CASE(s, {"semiempirical.gfn2-cpcmx-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 aqueous free energy of a polyoxymethylene oligomer",
                  {"chain"},
                  0.03,
                  1e-4})
{
    const int n = s.size(128);
    cpu::Frame frame(4 * n + 3);
    frame.box = cpu::Box::cubic(4.68 * n + 40.);
    int i = 0;
    auto site = [&](int z, double x, double y, double h) {
        frame.span(kAtom_atomic_number)[i] = z;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = z == 1 ? 1.008 : (z == 6 ? 12.011 : 15.999);
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = h;
        ++i;
    };
    site(1, -.78, .55, 0.);
    site(8, 0., 0., 0.);
    for (int j = 0; j < n; ++j)
    {
        const double x = 2.34 * j + 1.17;
        site(6, x, -.82, 0.);
        site(1, x, -1.45, .89);
        site(1, x, -1.45, -.89);
        site(8, x + 1.17, 0., 0.);
    }
    site(1, 2.34 * n + .78, .55, 0.);
    cpu::semiempirical::GFN2 method;
    method.set_solvation(cpu::semiempirical::CPCMX{"water"});
    method.set_max_iter(250);
    auto run = [&] { method.calc_energy(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("solution", method.last_energy(), "eV");
    s.metric("solvation", method.last_solvation_energy(), "eV");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
