#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "polyene.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-matrices-cpu --variant polyene --size 40 --threads 1
// Neutral C80H82 at 0 K, AMD EPYC 9965, one thread each. Best of two alternating
// Python calls after warm-up, including energy and retrieval of both AO matrices.
// Atomiverse 0.1.0 calc_energy and both getters took 0.27779 s at 2e-9 e SCC tolerance.
// tblite 0.8.0 GFN2-xTB singlepoint and both getters took 0.43274 s at accuracy
// 1e-4 with save-integrals enabled. Both allowed 500 iterations. After matching
// p axes the largest differences were 5.03e-9 e in P and 2.65e-11 in S.
ATV_PERF_CASE(s, {"semiempirical.gfn2-matrices-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 energy, AO density and overlap on an all-trans polyene at 0 K, size in double bonds",
                  {"polyene"}})
{
    const int pairs = s.size(40);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    cpu::linalg::RealMatrix density;
    cpu::linalg::RealMatrix overlap;
    const auto run = [&] {
        method.calc_energy(frame);
        density = method.last_density_matrix();
        overlap = method.last_overlap_matrix();
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
    // S is symmetric, so the elementwise product sums to trace(P S).
    const double electrons = std::inner_product(density.data(), density.data() + density.size(), overlap.data(), 0.);
    s.check_invariant("electron_count", std::abs(electrons - (10. * pairs + 2.)), 1e-8, "e",
                      "Four valence electrons per carbon and one per hydrogen");
}
} // namespace
