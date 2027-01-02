/// @file benchmarks/perf/semiempirical/dftb2_shell_scc_cpu.cpp
/// @brief Polar molecular formamide cluster, n copies along each axis.
/// atv_perf run --case semiempirical.dftb2-shell-scc-cpu --size 3 --threads 1
/// 27 formamides (162 atoms, 405 orbitals), mio-1-1, 0 K, mixing fraction 0.3,
/// SCC tolerance 1e-10 e, no restart. Python Evaluate.run used a full neighbor
/// list with a 21 Angstrom cutoff and 0.1 Angstrom skin. DFTB+ 26.1 used
/// ShellResolvedSCC, Broyden mixing, force output and results.tag.
/// AMD EPYC 9965, one busy thread each, one-minute load 67 to 81. Best of
/// three alternating warm runs: Evaluate.run 0.26565 s, direct calc_forces
/// 0.26340 s, DFTB+ 0.53583 s.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "formamide_cluster.h"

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
    formamide_cluster(frame, n);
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
