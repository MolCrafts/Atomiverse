#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_formamide.h"
#include "gfn1_phosphorothioate.h"
namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide clusters or a phosphorothioate chain",
                  {"formamide", "phosphorothioate"},
                  0.03,
                  1e-5})
{
    // atv_perf run --case semiempirical.gfn1-cpu --variant phosphorothioate --size 16 --threads 1 --repeats 1 --json -
    // 137 atoms, 600 orbitals, 300 K, one AMD EPYC 9655 thread. Best of five alternating warm gradients.
    // Native calc_forces 0.750280 s, xtb 6.8.0 singlepoint (accuracy 1e-4) 0.801694 s, Python calc_forces 0.760033 s.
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
    gfn1_formamide<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN1>(s);
}
} // namespace
