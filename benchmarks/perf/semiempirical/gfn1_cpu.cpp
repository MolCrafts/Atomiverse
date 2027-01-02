#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_formamide.h"
#include "gfn1_halides.h"
#include "gfn1_phosphorothioate.h"
#include "gfn1_polyene.h"
#include "gfn1_wiberg.h"
namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on molecular clusters, phosphorothioate or polyene chains",
                  {"formamide", "halides", "phosphorothioate", "polyene"},
                  0.03,
                  1e-5})
{
    if (s.variant() == "halides")
    {
        gfn1_halides<ATV::cpu::semiempirical::GFN1>(s);
        return;
    }
    // atv_perf run --case semiempirical.gfn1-cpu --variant phosphorothioate --size 16 --threads 1 --repeats 1 --json -
    // One AMD EPYC 9655 thread, 300 K, 500 iterations maximum. Best of five alternating warm gradients.
    // GFN1.calc_forces (2e-9 e) vs xtb 6.8.0 singlepoint (accuracy 1e-4) on the same chain:
    // 16 units (137 atoms): native 0.669388 s, Python 0.619939 s, xtb 0.811301 s.
    // 85 units (689 atoms): Python 59.565947 s, xtb 84.718739 s.
    if (s.variant() == "phosphorothioate")
    {
        auto frame = phosphorothioate(s.size(16));
        cpu::semiempirical::GFN1 model{0, 1, 300};
        model.set_convergence(2e-9);
        model.set_max_iter(500);
        auto run = [&] { model.calc_forces(frame); };
        s.warmup(run);
        s.measure(1, "call", run);
        s.metric("scc_iterations", model.last_scc_iterations(), "count");
        s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
        return;
    }
    if (s.variant() == "polyene")
    {
        gfn1_polyene(s);
        return;
    }
    gfn1_formamide<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN1>(s);
}

void aqueous_peptide(Session& s, cpu::semiempirical::GFN1::Solvation solvent, int size, std::string_view reference,
                     double total_ev, double solvent_ev)
{
    const int residues = s.size(size);
    auto frame = polyglycine::geometry(residues, false);
    cpu::semiempirical::GFN1 model{0, 1, 300};
    model.set_solvation(solvent);
    model.set_convergence(2e-9);
    model.set_max_iter(500);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    s.metric("solvation_energy", model.last_solvation_energy(), "eV");
    if (residues == size)
    {
        s.check_oracle("total", model.last_energy(), total_ev, 1e-4, 0., "eV", reference);
        s.check_oracle("solvent", model.last_solvation_energy(), solvent_ev, 1e-4, 0., "eV", reference);
    }
    s.check_invariant("shell_residual", model.last_scc_residual(), model.tol(), "e", "Maximum shell SCC residual");
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-alpb-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aqueous GFN1 ALPB forces on a neutral glycine chain",
                  {"peptide"}})
{
    aqueous_peptide(s, cpu::semiempirical::ALPB{"water"}, 120,
                    "xtb 6.8.0 --gfn 1 --alpb water --grad --etemp 300 --acc 0.0001 on H-(Gly)120-OH",
                    -45090.192642927606, -27.19942089484769);
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-gbsa-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Aqueous GFN1 GBSA forces on a neutral glycine chain",
                  {"peptide"}})
{
    aqueous_peptide(s, cpu::semiempirical::GBSA{"water"}, 144,
                    "xtb 6.8.0 --gfn 1 --gbsa water --grad --etemp 300 --acc 0.0001 on H-(Gly)144-OH",
                    -54080.076378799335, -37.31418266273259);
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-orbitals-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 spatial orbital spectrum and frontier gap with analytic forces",
                  {"polyene"}})
{
    gfn1_polyene(s);
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-wiberg-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 energy and Wiberg bond orders on an all-trans polyene, size in double bonds",
                  {"polyene"}})
{
    gfn1_wiberg<cpu::semiempirical::GFN1>(s);
}
} // namespace
