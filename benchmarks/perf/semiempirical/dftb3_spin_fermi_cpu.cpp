/// @file benchmarks/perf/semiempirical/dftb3_spin_fermi_cpu.cpp
/// @brief Fixed-spin [NH-CH2-CO]n-H doublet with shell-resolved PBE constants.
/// 3ob-3-1, full third order, DampXH 4, Fermi width k_B T in Ha for 10000 K.
/// Start from neutral atoms and converge charge and spin to 1e-10 e.
/// AMD EPYC 9965, GCC 15.2.0 FP64, one thread each. At 10 units (71 atoms),
/// alternate Python calc_forces on a prepared Frame with DFTB+ 26.1 through
/// results.tag using local SKF files. Best of five after one warm pair was
/// 0.211392 s and 0.389402 s respectively, including program startup for
/// DFTB+ (CPU time / wall time 1.00 and 0.84). Check both spectra, charges,
/// moments, entropy, internal and free energies and forces on every pair.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "radical_peptide.h"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb3-spin-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Thermal 3ob doublet forces, --size in amide units",
                  {"evaluate"}})
{
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(10);
    ATV::cpu::Frame frame(7 * n + 1);
    place_radical_peptide(frame, n);
    DFTB3 model{DftbSkSet::ThreeOb, 0, 2, 10000.};
    model.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    model.set_convergence(1e-10);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    const auto occ = model.last_occupations();
    const int bands = 19 * n + 1;
    if (occ.size() != 2 * static_cast<std::size_t>(bands) || !(model.last_entropy() > 0.))
        throw std::runtime_error("Expected two thermally occupied spin channels");
    const double alpha = std::accumulate(occ.begin(), occ.begin() + bands, 0.);
    const double beta = std::accumulate(occ.begin() + bands, occ.end(), 0.);
    s.check_invariant("alpha", std::abs(alpha - (11. * n + 1)), 1e-9, "e", "Fixed alpha count");
    s.check_invariant("beta", std::abs(beta - 11. * n), 1e-9, "e", "Fixed beta count");
    if (n == 10)
    {
        s.check_oracle("mermin_energy", model.last_energy(), -2801.3342806066094, 1e-4, 0., "eV",
                       "DFTB+ 26.1 results.tag, 3ob-3-1 doublet, 10 amide units, Fermi 10000 K");
    }
    s.metric("free_energy", model.last_energy(), "eV");
    s.metric("entropy", model.last_entropy(), "k_B");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
}
} // namespace
