#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn2-alpb-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aqueous GFN2 ALPB forces on a neutral glycine chain",
                  {"peptide"}})
{
    const int residues = s.size(120);
    auto frame = polyglycine::geometry(residues, false);
    cpu::semiempirical::GFN2 model;
    model.set_solvation(cpu::semiempirical::ALPB{"water"});
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.metric("solvation_energy", model.last_solvation_energy(), "eV");
    if (residues == 120)
    {
        constexpr auto reference = "xtb 6.8.0 --gfn 2 --alpb water --grad --etemp 0 --acc 0.0001 on H-(Gly)120-OH";
        s.check_oracle("total", model.last_energy(), -41995.72932873811, 1e-4, 0., "eV", reference);
        s.check_oracle("solvent", model.last_solvation_energy(), -29.3694813930473, 1e-4, 0., "eV", reference);
    }
    s.check_invariant("scc", model.last_scc_residual(), model.tol(), "e", "Maximum shell and multipole residual");
}
} // namespace
