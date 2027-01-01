/// @file benchmarks/perf/semiempirical/dftb3_spin_cpu.cpp
/// @brief Doublet [NH-CH2-CO]n-H. --size n gives 7n+1 atoms and 19n+1 orbitals.
/// 3ob-3-1 with full third order, DampXH exponent 4, PBE shell matrices,
/// 0 K and SCC 1e-10 e. Use fresh Python calc_forces calls alternating
/// with DFTB+ 26.1 through results.tag. Check E, charges, spins and forces.
/// AMD EPYC 9754, GCC 15.2.0 FP64, one active CPU thread each (CPU time / wall time
/// 0.996 to 1.000). At 112 repeats (785 atoms, 2129 orbitals), warm up both once,
/// then alternate five pairs. At one-minute load 34 to 77, the best times were
/// 68.512 s for Atomiverse and 108.050 s for DFTB+ 26.1 (1.58x).
/// After the spin workspace refactor, two pairs at load 22 to 84 gave
/// 69.972 s and 113.691 s respectively, with the same result checks.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "radical_peptide.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb3-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB3 doublet amide chain with shell-resolved spin and analytic forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(112);
    cpu::Frame frame(7 * n + 1);
    place_radical_peptide(frame, n);
    DFTB3 model{DftbSkSet::ThreeOb, 2};
    model.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    model.set_convergence(1e-10);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("cubic", model.last_e3(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    const auto& spins = model.last_mulliken_spin();
    s.check_invariant("spin_error", std::abs(std::accumulate(spins.begin(), spins.end(), 0.) - 1.), 1e-8, "e",
                      "One unpaired electron");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Charge and spin residual");
}
} // namespace
