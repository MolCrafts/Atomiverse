/// @file benchmarks/perf/semiempirical/dftb2_shell_scc_cpu.cpp
/// @brief Polar molecular formamide cluster, n copies along each axis.
/// atv_perf run --case semiempirical.dftb2-shell-scc-cpu --size 5 --threads 1
/// Alternating layers of 125 formamides (750 atoms, 1875 orbitals), mio-1-1,
/// 0 K, mixing fraction 0.3, SCC tolerance 1e-10 e, no restart. Pass the
/// coordinates in Bohr (1 Angstrom = 1.8897261245650618 Bohr) to DFTB+.
/// AMD EPYC 9754, one busy thread per program, one-minute load 24 to 44.
/// After a warm pair, best of five alternating Python calc_forces calls
/// and DFTB+ 26.1 ShellResolvedSCC runs with force output and results.tag
/// was 50.824 s and 60.847 s respectively. Each pair checked energy,
/// shell populations, atomic charges and all signed force components.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-shell-scc-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio shell SCC energy, populations and forces on formamide clusters",
                  {"formamide"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(5);
    cpu::Frame frame(6 * n * n * n);
    frame.box = cpu::Box::cubic(20. + 6. * n);
    constexpr int z[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{0., 0., 0.},      {1.22, .03, -.02},   {-.67, 1.17, .04},
                                 {-.54, -.96, .05}, {-1.68, 1.16, -.05}, {-.18, 2.05, .10}};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int copy = a / 6;
        const int i = copy / (n * n);
        const int j = copy / n % n;
        const int k = copy % n;
        const int orientation = k % 2 == 0 ? 1 : -1;
        frame.span(kAtom_atomic_number)[a] = z[a % 6];
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = orientation * xyz[a % 6][0] + 5.1 * i;
        frame.span(kAtom_y)[a] = orientation * xyz[a % 6][1] + 5.25 * j;
        frame.span(kAtom_z)[a] = xyz[a % 6][2] + 3.65 * k;
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_shell_resolved_scc(true);
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
}
} // namespace
