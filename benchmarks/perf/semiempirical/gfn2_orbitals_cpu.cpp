#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "polyene.h"

#include <cmath>

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn2-orbitals-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 energy and orbital spectrum of an all-trans polyene at 0 K, size in double bonds",
                  {"polyene"}})
{
    const int pairs = s.size(272);
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN2 method;
    method.set_convergence(1e-8);
    method.set_max_iter(250);
    auto run = [&] { method.calc_energy(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("gap", method.last_homo_lumo_gap(), "eV");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
    const double expected = 10. * pairs + 2.;
    const auto levels = method.last_orbital_energies();
    s.check_invariant("level_count", std::abs(static_cast<double>(levels.size()) - expected), 0., "count",
                      "Four levels per carbon and one per hydrogen");
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - expected), 1e-9, "e",
                      "Four valence electrons per carbon and one per hydrogen");
    if (pairs == 272)
    {
        s.check_oracle("gap", method.last_homo_lumo_gap(), 1.17631611, 1e-4, 0., "eV",
                       "xtb 6.8.0 C544H546 --gfn 2 --etemp 0 --acc 0.0005 --iterations 250 --norestart --json");
    }
}
} // namespace
