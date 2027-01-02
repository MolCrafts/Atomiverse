/// @file benchmarks/perf/semiempirical/dftb2_3ob_spin_cpu.cpp
/// @brief Neutral doublet [NH-CH2-CO]n-H, with a terminal nitrogen radical.
/// --size n sets the repeat count (7n+1 atoms, 19n+1 orbitals).
/// AMD EPYC 9754, --size 104 (729 atoms, 1977 orbitals), one active CPU thread each.
/// At 0 K, 3ob-3-1, explicit PBE shell matrices, SCC 1e-10 e, no restart. After one warm-up,
/// alternate fresh Python calc_forces and DFTB+ 26.1 (executable through results.tag).
/// Best of five pairs at one-minute load 23-82 was 65.151 s and 91.582 s respectively.
/// After separating the SCC stages, two more pairs at load 23-30 gave 79.770 s and 106.798 s.
/// Each pair checked energy, charges, atomic spins and every force component.
///
/// --variant fermi --size 10 uses the same doublet at 5000 K (71 atoms, 191 orbitals).
/// AMD EPYC 9965, one thread each, 3ob-3-1 PBE shell spin, SCC 1e-10 e, no restart.
/// After a warm pair, the best of five alternating Python calc_forces calls and
/// DFTB+ 26.1 runs (local executable and SK files through results.tag) took
/// 0.141012 s and 0.361790 s. Each pair checked both energies, entropy, occupations,
/// charges, atomic spins and signed forces.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "radical_peptide.h"

#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-3ob-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob doublet amide chain with shell-resolved spin and analytic forces",
                  {"evaluate", "fermi"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const bool thermal = s.variant() == "fermi";
    const int n = s.size(thermal ? 10 : 104);
    cpu::Frame frame(7 * n + 1);
    place_radical_peptide(frame, n);
    DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 2, thermal ? 5000. : 0.};
    model.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    model.set_convergence(1e-10);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    if (thermal)
    {
        const auto occ = model.last_occupations();
        const int bands = 19 * n + 1;
        if (occ.size() != 2 * static_cast<std::size_t>(bands) || !(model.last_entropy() > 0.))
            throw std::runtime_error("Expected two thermal spin channels");
        const double alpha = std::accumulate(occ.begin(), occ.begin() + bands, 0.);
        const double beta = std::accumulate(occ.begin() + bands, occ.end(), 0.);
        s.check_invariant("alpha_error", std::abs(alpha - (11 * n + 1)), 1e-9, "e", "Doublet alpha population");
        s.check_invariant("beta_error", std::abs(beta - 11 * n), 1e-9, "e", "Doublet beta population");
    }
    const auto& spins = model.last_mulliken_spin();
    s.check_invariant("spin_error", std::abs(std::accumulate(spins.begin(), spins.end(), 0.) - 1.), 1e-8, "e",
                      "One unpaired electron");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Charge and spin residual");
}
} // namespace
