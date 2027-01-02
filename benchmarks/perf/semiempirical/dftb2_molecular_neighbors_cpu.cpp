/// @file benchmarks/perf/semiempirical/dftb2_molecular_neighbors_cpu.cpp
/// @brief Full molecular rows for the DFTB2 energy, gross charges and forces.
/// --size 3: 27 neutral formamides, 162 atoms, 0 K, atomic SCC to 1e-10 e.
/// Python Evaluate.run with a 22 Angstrom cutoff and 0.1 Angstrom skin,
/// alternating with DFTB+ 26.1 through results.tag, including process startup
/// and local SK file reads. One thread each on AMD EPYC 9965, best of five
/// after warm-up. Energy, gross charges and all signed forces checked each time.
/// mio-1-1: 0.288332 s vs 0.613526 s. 3ob-3-1: 0.270734 s vs 0.780051 s.
#include "../core/perf.h"
#include "formamide_cluster.h"

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-molecular-neighbors-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB2 formamide cluster with a full molecular neighbor list",
                  {"mio", "3ob"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(3);
    cpu::Frame frame(6 * n * n * n);
    formamide_cluster(frame, n);
    DFTB2 method{s.variant() == "mio" ? DftbSkSet::MioSketch : DftbSkSet::ThreeOb, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    cpu::Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor(cpu::NeighborList<>{9. * n - 5., .1});
    driver.set_evaluator_ref(method);
    auto run = [&] { driver.run(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("charge_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
