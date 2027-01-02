#include "gfn2_radical.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// --variant alkyl --size 64 --threads 1. C64H129 doublet at 0 K, one AMD EPYC 9965 thread.
// Best of five alternating warm calls: calc_energy 0.397070 s, tblite 0.8.0 singlepoint 0.648283 s.
// The gaps use the 193rd alpha and 192nd beta occupied levels and their next levels.
ATV_PERF_CASE(s, {"semiempirical.gfn2-spin-spectra-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN2 energy and both spin spectra of a neutral alkyl doublet at 0 K, size in carbons",
                  {"alkyl"}})
{
    const int carbons = s.size(64);
    auto frame = alkyl(carbons);
    cpu::semiempirical::GFN2 method{0, 2, cpu::semiempirical::DftbBoundary::cluster, 1.};
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    auto run = [&] { method.calc_energy(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    s.metric("alpha_gap", method.last_alpha_homo_lumo_gap(), "eV");
    s.metric("beta_gap", method.last_beta_homo_lumo_gap(), "eV");
    s.check_invariant("residual", method.last_scc_residual(), method.tol(), "a.u.", "Maximum SCC residual");
    const double levels = 6. * carbons + 1.;
    s.check_invariant("alpha_levels",
                      std::abs(static_cast<double>(method.last_alpha_orbital_energies().size()) - levels), 0., "count",
                      "One alpha level per basis function");
    s.check_invariant("beta_levels", std::abs(static_cast<double>(method.last_beta_orbital_energies().size()) - levels),
                      0., "count", "One beta level per basis function");
    if (carbons == 64)
    {
        constexpr auto source = "tblite 0.8.0 GFN2-xTB C64H129, uhf 1, spin-polarization 1, 0 K, accuracy 1e-4, "
                                "max-iter 500, orbital-energies times 27.211386245988 eV/Eh";
        s.check_oracle("alpha_gap", method.last_alpha_homo_lumo_gap(), 10.24480291, 1e-4, 0., "eV", source);
        s.check_oracle("beta_gap", method.last_beta_homo_lumo_gap(), 2.33830043, 1e-4, 0., "eV", source);
    }
}
} // namespace
