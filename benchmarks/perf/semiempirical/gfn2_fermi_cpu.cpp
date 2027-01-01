#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "gfn1_polyene.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn2-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 free energy and analytic forces on an all-trans polyene at 10000 K, size in double bonds",
                  {"polyene"}})
{
    const int pairs = s.size(224);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN2 method{0, 1, cpu::semiempirical::DftbBoundary::cluster, 0., 10000.};
    method.set_max_iter(250);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("entropy", method.last_entropy(), "k_B");
    if (pairs == 224)
    {
        s.check_oracle("free_energy", method.last_energy(), -32294.63127221677, 1e-4, 0., "eV",
                       "xtb 6.8.0 C448H450 --gfn 2 --etemp 10000 --acc 0.0005 --iterations 250 --grad --json");
    }
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - (10. * pairs + 2)), 1e-9, "e",
                      "Four valence electrons per carbon and one per hydrogen");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
}
} // namespace
