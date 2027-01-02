#include "../polyglycine_geometry.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#endif
#include <cmath>

namespace
{
using namespace atv_perf;

// --variant peptide --size 12 --threads 1. Neutral H-(Gly)12-OH minus
// one H on the first alpha carbon, 86 atoms, 270 orbitals, 10000 K.
// Maximum shell residual 1e-11 e, zero starting charges. Median of five
// calls after one warm-up: 0.131 s on one AMD EPYC 9655 thread and 0.062 s
// on a GeForce RTX 5090 (FP64). Fresh single points at accuracy 0.0001 and
// 500 iterations at most took 0.139803 s with xtb 6.8.0 and 0.159324 s
// with tblite 0.8.0.
template <class Method>
void radical_forces(Session& s)
{
    const int residues = s.size(12);
    auto frame = polyglycine::geometry(residues, true);
    Method method(0, 2, 10000.);
    method.set_convergence(1e-11);
    method.set_max_iter(500);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.check_invariant("shell_residual", method.last_scc_residual(), method.tol(), "e", "Maximum shell SCC residual");
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - (22. * residues + 7.)), 1e-9, "e",
                      "Neutral doublet after removing one alpha hydrogen");
    if (residues == 12)
    {
        s.check_oracle("free_energy", method.last_energy(), -4635.012706001943, 1e-4, 0., "eV",
                       "xtb 6.8.0 GFN1 peptide radical, 10000 K, UHF 1, accuracy 0.0001");
    }
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-open-shell-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 forces on a polyglycine doublet at 10000 K",
                  {"peptide"}})
{
    radical_forces<ATV::cpu::semiempirical::GFN1>(s);
}

#ifdef ATV_HAS_CUDA
ATV_PERF_CASE(s, {"semiempirical.gfn1-open-shell-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN1 forces on a polyglycine doublet at 10000 K",
                  {"peptide"}})
{
    radical_forces<ATV::cuda::semiempirical::GFN1>(s);
}
#endif
} // namespace
