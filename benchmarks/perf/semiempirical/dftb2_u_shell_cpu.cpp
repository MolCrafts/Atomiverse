/// @file benchmarks/perf/semiempirical/dftb2_u_shell_cpu.cpp
/// @brief All-trans H-(CH=N)n-H, mio-1-1 with FLL on each nitrogen sp block.
/// The default uses 0 K.
/// atv_perf run --case semiempirical.dftb2-u-shell-cpu --size 272 --threads 1
/// At 272 repeats (818 atoms, 2450 orbitals), use U-J = 2 eV, atomic SCC
/// tolerance 1e-10 e, mixing 0.3 and no restart. Send coordinates in Bohr
/// (1 angstrom = 1.8897261245650618 Bohr) and U-J in Ha (1 Ha = 27.211386245988 eV).
/// AMD EPYC 9754, one active thread each, one-minute load 36 to 79.
/// After a warm pair, the best of five alternating Python calc_forces calls
/// and DFTB+ 26.1 OrbitalPotential FLL runs with force output and results.tag
/// took 56.733 s and 70.843 s respectively. Each pair checked total energy,
/// shell populations, gross charges and every signed force component.
///
/// atv_perf run --case semiempirical.dftb2-u-shell-cpu --variant fermi --size 24 --threads 1
/// Same settings with Fermi filling at 20000 K (kBT in Ha), 74 atoms and
/// 218 orbitals. AMD EPYC 9965, one thread each, one warm pair followed by
/// five alternating pairs. Best wall times were 0.16841 s for Python
/// calc_forces and 0.60706 s for DFTB+ 26.1 including local mio file reads
/// and results.tag. Each pair checked Mermin energy, charges, occupations,
/// electron count and all signed forces.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "polyene.h"

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-u-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Self-consistent orbital +U on a conjugated imine chain",
                  {"forces", "fermi"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const bool thermal = s.variant() == "fermi";
    const int n = s.size(thermal ? 24 : 272);
    cpu::Frame frame(3 * n + 2);
    frame.box = cpu::Box::cubic(4. * n + 30.);
    polyene(frame, n, true);
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, thermal ? 20000. : 0.};
    method.set_hubbard_correction({{7, {"sp", 2.}}});
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("block_residual", method.last_scc_residual(), method.tol(), "e",
                      "Largest block or charge change");
    if (thermal)
    {
        s.metric("entropy", method.last_entropy(), "k_B");
        s.check_invariant("electron_count", method.last_electron_count() - (10. * n + 2.), 1e-9, "e",
                          "Neutral imine chain");
    }
}
} // namespace
