#include "../polyglycine_geometry.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-gbsa-cpu --size 128 --threads 1
// H-(Gly)128-OH, 899 atoms at 0 K. On an AMD EPYC 9754, one active thread
// per program (task CPU times), one warm-up and five alternating pairs.
// Best Python GFN2.calc_forces with GBSA("water") took 37.5648 s at 1e-8 e.
// Best xtb 6.8.0 took 59.5356 s with --gfn 2 --gbsa water --grad --etemp 0
// --acc .0005 --iterations 500 --norestart --parallel 1. Both used over
// 99% of one core. Larger trials at 144, 152, 160 and 168 residues reached
// the 120 s limit for at least one reference call.
ATV_PERF_CASE(s, {"semiempirical.gfn2-gbsa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aqueous GFN2 GBSA forces on a neutral glycine chain",
                  {"peptide"}})
{
    const int residues = s.size(128);
    auto frame = polyglycine::geometry(residues, false);
    cpu::semiempirical::GFN2 method;
    method.set_solvation(cpu::semiempirical::GBSA{"water"});
    method.set_convergence(1e-8);
    method.set_max_iter(500);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("solvation_energy", method.last_solvation_energy(), "eV");
    if (residues == 128)
    {
        constexpr auto reference = "xtb 6.8.0 --gfn 2 --gbsa water --grad --etemp 0 --acc .0005 on H-(Gly)128-OH";
        s.check_oracle("total", method.last_energy(), -1645.672881287412 * units::kHartreeInEv, 1e-4, 0., "eV",
                       reference);
        s.check_oracle("solvent", method.last_solvation_energy(), -0.863101636640 * units::kHartreeInEv, 1e-4, 0., "eV",
                       reference);
    }
    s.check_invariant("scc_residual", method.last_scc_residual(), method.tol(), "e", "Maximum SCC residual");
}
} // namespace
