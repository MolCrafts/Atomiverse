#include <cmath>
#include <numeric>

#include "atomiverse/cpu/semiempirical/ipea.h"
#include "gfn1_phosphorothioate.h"
#include "nddo_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.ipea-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA energy and analytic forces on distorted water clusters",
                  {"fresh"},
                  0.03,
                  1e-5})
{
    auto frame = nddo_water::water_cluster(s.size(64));
    const auto calls = s.steps(1);
    cpu::semiempirical::IPEA method;
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(static_cast<double>(calls), "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            run();
    });
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "shell population residual");
}

// MeO–[P(=S)(OMe)–O]n–Me, neutral singlet at 300 K. Compare IPEA.calc_forces
// with tblite 0.8.0 IPEA1-xTB singlepoint, accuracy 0.01 (1e-8 Eh, 2e-7 e),
// 250 iterations and damping 0.4. Alternate five calls each after warm-up.
// Best wall times on one AMD EPYC 9754 thread (99.99% CPU load for both)
// at 65 repeats (529 atoms, 2562 orbitals): Python 61.4190 s, tblite 0.8.0
// 86.3636 s. Each pair agreed within 1e-4 eV, 1e-4 e and 1e-3 eV/Å.
// At 54 repeats (441 atoms), the same comparison also included xtb 6.8.0
// --gfn 1 --vparam param_ipea-xtb.txt --grad --acc 0.01 --etemp 300 --norestart.
// Python took 32.6047 s, tblite 0.8.0 took 47.6794 s and xtb 6.8.0 took 34.1439 s.
ATV_PERF_CASE(s, {"semiempirical.ipea-ps-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "IPEA forces on phosphorothioate oligomers, size in repeat units",
                  {"phosphorothioate"},
                  0.03,
                  1e-5})
{
    auto frame = phosphorothioate(s.size(12));
    cpu::semiempirical::IPEA method;
    method.set_convergence(2e-7);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1., "call", run);
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell population residual");
    const auto sum = [&](auto key) {
        const auto values = frame.span(key);
        return std::accumulate(values.data(), values.data() + frame.nlocal(), 0.);
    };
    s.check_invariant("net_charge", sum(kAtom_charge), 1e-9, "e", "Neutral oligomer");
    s.check_invariant("net_force", std::hypot(sum(kAtom_fx), sum(kAtom_fy), sum(kAtom_fz)), 1e-8, "eV/A",
                      "Translation invariance");
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
}
} // namespace
