#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "polyene.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using namespace atv_perf;

void thermal_polyene(Session& s, int pairs, int charge, double spin_scale = 0.)
{
    cpu::Frame frame(4 * pairs + 2);
    set_polyene(frame);
    cpu::semiempirical::GFN2 method{charge, 1 + charge, cpu::semiempirical::DftbBoundary::cluster, spin_scale, 10000.};
    method.set_convergence(1e-8);
    method.set_max_iter(250);
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("free_energy_ev", method.last_energy(), "eV");
    s.metric("entropy", method.last_entropy(), "k_B");
    if (charge == 0 && pairs == 224)
    {
        s.check_oracle("free_energy", method.last_energy(), -32294.63127221677, 1e-4, 0., "eV",
                       "xtb 6.8.0 C448H450 --gfn 2 --etemp 10000 --acc 0.0005 --iterations 250 --grad --json");
    }
    if (charge == 1)
    {
        if (spin_scale == 0. && pairs == 224)
        {
            s.check_oracle("free_energy", method.last_energy(), -32286.16863153359, 1e-4, 0., "eV",
                           "xtb 6.8.0 C448H450+ --gfn 2 --chrg 1 --uhf 1 --etemp 10000 --acc 0.0005 --iterations 250 "
                           "--grad --json");
        }
        if (spin_scale == 1. && pairs == 20)
        {
            s.check_oracle("free_energy", method.last_energy(), -2898.3565454613813, 1e-4, 0., "eV",
                           "tblite 0.8.0 GFN2-xTB C40H42+ doublet, spin-polarization 1, 10000 K, accuracy 0.0005");
        }
        const auto alpha = method.last_alpha_occupations();
        const auto beta = method.last_beta_occupations();
        const double spin =
            std::accumulate(alpha.begin(), alpha.end(), 0.) - std::accumulate(beta.begin(), beta.end(), 0.);
        s.check_invariant("spin", std::abs(spin - 1.), 1e-9, "e", "One excess alpha electron in the radical cation");
    }
    s.check_invariant("electron_count", std::abs(method.last_electron_count() - (10. * pairs + 2 - charge)), 1e-9, "e",
                      "Four valence electrons per carbon and one per hydrogen, minus charge");
    s.check_invariant("scc", method.last_scc_residual(), method.tol(), "e", "Maximum shell and multipole residual");
}

ATV_PERF_CASE(s, {"semiempirical.gfn2-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 free energy and analytic forces on an all-trans polyene at 10000 K, size in double bonds",
                  {"polyene"}})
{
    thermal_polyene(s, s.size(224), 0);
}

ATV_PERF_CASE(s, {"semiempirical.gfn2-spin-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 forces on an all-trans doublet polyene cation at 10000 K, size in double bonds",
                  {"polyene"}})
{
    thermal_polyene(s, s.size(224), 1);
}

// --size 20 --threads 1: C40H42+ at 10000 K (k_B = 3.166808578545117e-6 Eh/K).
// Best of five alternating warm force calls on one AMD EPYC 9965 thread:
// Atomiverse 0.157154 s, tblite 0.8.0 singlepoint 0.189832 s. Both use
// spin scale 1, charge +1, uhf 1, SCC target 1e-8 e and at most 250 steps.
ATV_PERF_CASE(s, {"semiempirical.gfn2-spinp-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Spin-polarized GFN2 forces on an all-trans doublet polyene cation at 10000 K, size in double bonds",
                  {"polyene"}})
{
    thermal_polyene(s, s.size(20), 1, 1.);
}
} // namespace
