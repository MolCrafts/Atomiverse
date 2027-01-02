/// @file benchmarks/perf/semiempirical/dftb2_onsite_spin_cpu.cpp
/// @brief Doublet [NH-CH2-CO]n-H with PBE on-site integrals and collinear spin.
/// atv_perf run --case semiempirical.dftb2-onsite-spin-cpu --size 10 --threads 1
/// On one AMD EPYC 9965 thread, 71 atoms, mio-1-1 at 0 K, SCC 1e-10 e, no restart.
/// With local SK files, best of five alternating pairs after warm-up: Python
/// calc_forces 0.21341 s and DFTB+ 26.1 from launch through results.tag 0.75880 s.
/// Its internal wall clock (TimingVerbosity=2) gave 0.41 s excluding startup.
/// Each pair checked energy, atomic charges, spins and every signed force.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "radical_peptide.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-onsite-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio on-site correction for a doublet peptide radical",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(10);
    cpu::Frame frame(7 * n + 1);
    place_radical_peptide(frame, n);
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 2};
    model.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    model.set_onsite_correction(
        std::vector<DftbOnsiteIntegral>{{1, {0}, {0}},
                                        {6, {0, .04973, .04973, -.01203}, {0, .10512, .10512, .02643}},
                                        {7, {0, .06816, .06816, -.00879}, {0, .12770, .12770, .03246}},
                                        {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}});
    model.set_convergence(1e-10);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    const auto& spins = model.last_mulliken_spin();
    s.check_invariant("spin_error", std::abs(std::accumulate(spins.begin(), spins.end(), 0.) - 1.), 1e-8, "e",
                      "One unpaired electron");
    s.check_invariant("block_residual", model.last_scc_residual(), model.tol(), "e", "Charge and spin blocks");
}
} // namespace
